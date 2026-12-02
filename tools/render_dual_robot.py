#!/usr/bin/env python3
"""Render both robots and the active operation from a dual simulation recording."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

os.environ.setdefault('MUJOCO_GL', 'egl')

import mujoco
import numpy as np

from factory_look import load_factory_model, write_png
from lab_look import load_lab_model

LAYOUT_WIDTH, LAYOUT_HEIGHT = 1280, 720
SHELF_PHASES = {'OPEN', 'WITHDRAW', 'SETTLE'}
LOOK_PALETTES = {
    'original': ([21, 27, 34], [65, 79, 94]),
    'factory': ([24, 26, 27], [112, 91, 55]),
    'lab': ([241, 239, 234], [173, 169, 157]),
}
VIEW_TITLES = {'standard': '全景', 'side': '水平正交侧视', 'oblique': '低位斜前方全景'}
# Strokes in the chest plate's horizontal and vertical axes, in metres.
CHEST_NUMBER_STROKES = (
    (((-.014, .017), (0., .028)), ((0., .028), (0., -.026)),
     ((-.014, -.026), (.014, -.026))),
    (((-.017, .019), (-.009, .027)), ((-.009, .027), (.012, .027)),
     ((.012, .027), (.018, .020)), ((.018, .020), (.018, .010)),
     ((.018, .010), (-.017, -.019)), ((-.017, -.019), (-.017, -.026)),
     ((-.017, -.026), (.018, -.026))),
)


def label(stage, phase, can, quiet=False):
    if stage == 'A_BOX':
        if phase in {'WALK_BACK', 'TURN_LOADED', 'STOP_BEFORE_TURN', 'STOP_AFTER_TURN',
                     'LOCO_LOADED_HOLD', 'STOP_OVER_TARGET'}:
            return '1 号搬运货箱', '双臂保持搬箱姿态，2 号原地待机' if quiet else 'Loco 控制腿和腰，双臂保持搬箱姿态'
        if phase in {'REACH_AT_TARGET', 'LOWER_REVERSE', 'OPEN', 'NEAR_CLEAR', 'RETRACT'}:
            return '1 号放箱并松手', 'Reach 控制放箱，确认接收台承重'
        return '1 号从取箱台拿起货箱', 'Reach 控制取箱，2 号在侧方待机'
    if stage == 'A_RETREAT':
        return '1 号后退让行', '1 号退回取箱区附近，2 号等待交接'
    if stage == 'B_STAGE':
        return '2 号上前接手', '2 号上前抬左手，1 号放下双臂待机' if quiet else '1 号已退至待机点，2 号走向接收台'
    if stage == 'DONE':
        return '三瓶已独立上架', '两台机器人均无瓶身接触，1 号在取箱区附近待机'
    if phase.startswith('RETURN'):
        return '2 号空手返回接收台', 'Loco 控制站位，准备拿取下一瓶'
    number = {0: '第一瓶', 2: '第二瓶', 1: '第三瓶'}[can]
    hand = '右手' if can == 1 else '左手'
    if phase.startswith('SHELF') or phase in SHELF_PHASES:
        return f'2 号将{number}放上货架', f'{hand}执行上架，确认架面承重和松手'
    if phase in {'WALK_TO_SHELF', 'FIRST_CRADLE_TRIM', 'THIRD_TABLE_CLEAR', 'CARRY_RETRACT',
                 'CARRY_TILTED', 'GRIP_CRADLE', 'UPRIGHT'}:
        return f'2 号转运{number}', 'Loco 控制腿和腰，IK 双臂维持持瓶姿态'
    return f'2 号拿取{number}', f'{hand}抓取，腰腿使用 Loco，双臂使用 IK'


def ass_time(seconds):
    ticks = round(seconds * 100)
    return f'{ticks // 360000}:{ticks // 6000 % 60:02}:{ticks // 100 % 60:02}.{ticks % 100:02}'


def subtitles(path, cues, demo_end, speed, look='original', view='standard'):
    # Explicit positions keep the title, legends, and captions outside the picture.
    primary, secondary = ('&H00373229', '&H00635A51') if look == 'lab' else ('&H00F4F1ED', '&H00BDC5CC')
    header = f'''[Script Info]
ScriptType: v4.00+
PlayResX: 1280
PlayResY: 720
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Large,Noto Sans CJK SC,27,{primary},&H00FFFFFF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1
Style: Small,Noto Sans CJK SC,17,{secondary},&H00FFFFFF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,0,0,7,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
'''
    def line(start, end, style, x, y, title):
        return (f'Dialogue: 0,{ass_time(start)},{ass_time(end)},{style},,0,0,0,,'
                + rf'{{\an7\pos({x},{y})}}' + title + '\n')
    header += line(0, demo_end, 'Large', 22, 11, '双机器人协作 · 搬箱与三瓶上架')
    header += line(0, demo_end, 'Small', 24, 47, f'MuJoCo 实录   |   {speed}×')
    header += line(0, demo_end, 'Small', 930, 24, '1 号 A 搬箱      2 号 B 上架')
    header += line(0, demo_end, 'Small', 25, 75, VIEW_TITLES[view])
    header += line(0, demo_end, 'Small', 811, 75, '操作视角')
    for start, end, (title, description) in cues:
        header += line(start, end, 'Large', 24, 646, title)
        header += line(start, end, 'Small', 28, 681, description)
    path.write_text(header)


class DualFrames:
    def __init__(self, scene, look='original', view='standard', height=LAYOUT_HEIGHT):
        self.look = look
        if look == 'lab':
            self.model = load_lab_model(scene)
        elif look == 'factory':
            self.model = load_factory_model(scene)
        else:
            self.model = mujoco.MjModel.from_xml_path(str(scene))
        self.data = mujoco.MjData(self.model)
        self.chests = [self.model.body(name).id for name in ('waist_pitch_link', 'b_waist_pitch_link')]
        self.height = height
        self.width = LAYOUT_WIDTH * height // LAYOUT_HEIGHT

        # Lay out both camera viewports on the final pixel grid before rendering.
        def span(start, stop):
            return slice(round(start * height / LAYOUT_HEIGHT), round(stop * height / LAYOUT_HEIGHT))

        self.panel_rows = span(101, 633)
        self.main_cols = span(18, 796)
        self.detail_cols = span(814, 1262)
        self.divider = (span(66, 67), span(22, 1258))
        panel_height = self.panel_rows.stop - self.panel_rows.start
        main_width = self.main_cols.stop - self.main_cols.start
        detail_width = self.detail_cols.stop - self.detail_cols.start
        buffer = self.model.vis.global_
        buffer.offwidth = max(buffer.offwidth, main_width, detail_width)
        buffer.offheight = max(buffer.offheight, panel_height)
        self.main = mujoco.Renderer(self.model, height=panel_height, width=main_width)
        self.detail = mujoco.Renderer(self.model, height=panel_height, width=detail_width)
        self.wide = mujoco.MjvCamera()
        self.wide.lookat[:] = [-.22, 1.13, .77]
        self.wide.distance, self.wide.azimuth, self.wide.elevation = 4.9, 144, -24
        if look == 'factory':
            self.wide.lookat[:] = [-.22, .98, .86]
            self.wide.distance, self.wide.elevation = 4.92, -22
        elif look == 'lab':
            self.wide.lookat[:] = [-.20, .96, 1.00]
            self.wide.distance, self.wide.elevation = 5.20, -18
        if view == 'side':
            # A level orthographic view gives a stable vertical reference on both returns.
            self.wide.lookat[:] = [-.33, 1.03, .82]
            self.wide.distance, self.wide.azimuth, self.wide.elevation = 3.55, 166, 0
            self.wide.orthographic = True
        elif view == 'oblique':
            self.wide.lookat[:] = [-.20, .99, .92]
            self.wide.distance, self.wide.azimuth, self.wide.elevation = 5.0, 205, -11
        self.close = mujoco.MjvCamera()
        self.close.elevation = -18
        self.a = self.model.body('base_link').id
        self.b = self.model.body('b_base_link').id
        self.box = self.model.body('cargo_crate').id
        self.cans = [self.model.body(name).id for name in ('test_cylinder', 'test_cylinder_2', 'test_cylinder_3')]

    def close_renderers(self):
        self.main.close()
        self.detail.close()

    def add_chest_numbers(self, scene):
        # Decorations enter only the renderer's scene and follow each torso.
        for body, strokes in zip(self.chests, CHEST_NUMBER_STROKES):
            center = self.data.xpos[body]
            matrix = self.data.xmat[body].reshape(3, 3)
            plate = center + matrix @ [.133, .008, .320]
            mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_BOX,
                               [.002, .034, .043], plate, matrix.ravel(), [.19, .18, .17, 1.])
            scene.ngeom += 1
            for (y0, z0), (y1, z1) in strokes:
                stroke = scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(stroke, mujoco.mjtGeom.mjGEOM_CAPSULE,
                                   [0., 0., 0.], plate, matrix.ravel(), [.96, .94, .90, 1.])
                start = center + matrix @ [.136, .008 + y0, .320 + z0]
                end = center + matrix @ [.136, .008 + y1, .320 + z1]
                mujoco.mjv_connector(stroke, mujoco.mjtGeom.mjGEOM_CAPSULE, .0036, start, end)
                scene.ngeom += 1

    def frame(self, t, qpos, qvel, stage, phase, can):
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel
        self.data.time = t
        mujoco.mj_forward(self.model, self.data)
        p = self.data.xpos
        if stage == 'DONE':
            self.close.lookat[:] = np.mean(p[self.cans], axis=0) + [0, 0, .01]
            self.close.distance, self.close.azimuth = 1.36, 252
        elif stage == 'A_BOX':
            self.close.lookat[:] = .42 * p[self.a] + .58 * p[self.box] + [0, 0, .04]
            turn = np.clip((p[self.box, 1] - .55) / 1.25, 0., 1.)
            self.close.distance, self.close.azimuth = 2.04, 161 + 59 * turn**2 * (3 - 2 * turn)
        elif stage in {'A_RETREAT', 'B_STAGE'}:
            self.close.lookat[:] = p[self.a if stage == 'A_RETREAT' else self.b] + [0, 0, .06]
            self.close.distance, self.close.azimuth = 2.4, 231
        elif phase.startswith('RETURN') or phase == 'BASE_APPROACH':
            self.close.lookat[:] = p[self.b] + [0, 0, .07]
            self.close.distance, self.close.azimuth = 2.01, 239
        else:
            self.close.lookat[:] = p[self.cans[can]] + [0, 0, .092]
            shelf_view = phase.startswith('SHELF') or phase in SHELF_PHASES
            self.close.distance = 1.40 if shelf_view else 1.28
            self.close.azimuth = 263 if shelf_view else (221 if can == 1 else 238)
        self.main.update_scene(self.data, camera=self.wide)
        self.add_chest_numbers(self.main.scene)
        image = np.empty((self.height, self.width, 3), dtype=np.uint8)
        background, divider = LOOK_PALETTES[self.look]
        image[:] = background
        image[self.panel_rows, self.main_cols] = self.main.render()
        self.detail.update_scene(self.data, camera=self.close)
        self.add_chest_numbers(self.detail.scene)
        image[self.panel_rows, self.detail_cols] = self.detail.render()
        image[self.divider] = divider
        return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--speed', type=int, choices=(1, 4), default=4)
    parser.add_argument('--look', choices=('original', 'factory', 'lab'), default='lab')
    parser.add_argument('--view', choices=VIEW_TITLES, default='oblique',
                        help='Select the camera in the main panel.')
    parser.add_argument('--height', type=int, choices=(720, 1080), default=LAYOUT_HEIGHT,
                        help='Output height in pixels for native 16:9 rendering.')
    parser.add_argument('--preview-at', type=float)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists() or out.suffix != ('.png' if args.preview_at is not None else '.mp4'):
        parser.error('Use a new MP4 filename, or a PNG filename for a preview')
    out.parent.mkdir(parents=True, exist_ok=True)
    recording = args.run / 'states_50hz.npz'
    with np.load(recording, allow_pickle=False) as archive:
        data = dict(archive)
    report = json.loads((args.run / 'report.json').read_text())
    if not np.allclose(np.diff(data['time_s']), .02, rtol=0., atol=1e-8):
        parser.error('Expected a continuous 50Hz recording')
    scene = (args.run / 'scene.xml').resolve()
    renderer = DualFrames(scene, args.look, args.view, args.height)
    try:
        def frame(i):
            return renderer.frame(*(data[k][i] for k in ('time_s', 'qpos', 'qvel', 'stage', 'phase', 'active_can_index')))

        if args.preview_at is not None:
            i = int(np.argmin(abs(data['time_s'] - args.preview_at)))
            write_png(out, frame(i))
            return
        chosen = list(range(0, len(data['time_s']), args.speed * 2))
        end_frames = 50 if report['success'] else 0
        groups = []
        for n, i in enumerate(chosen):
            cue = label(data['stage'][i], data['phase'][i], int(data['active_can_index'][i]),
                        quiet=report.get('quiet_stance', False))
            if not groups or cue != groups[-1][1]:
                groups.append((n, cue))
        if end_frames:
            groups.append((len(chosen), label('DONE', '', -1)))
        frame_count = len(chosen) + end_frames
        cues = [(n / 25, end / 25, cue) for ((n, cue), end) in
                zip(groups, [g[0] for g in groups[1:]] + [frame_count])]
        with tempfile.TemporaryDirectory(prefix='dual-robot-video-') as tmp:
            subtitles(Path(tmp) / 'labels.ass', cues, frame_count / 25, args.speed, args.look, args.view)
            ffmpeg = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-n', '-filter_threads', '1',
                      '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{renderer.width}x{renderer.height}', '-r', '25',
                      '-i', '-', '-vf', 'ass=labels.ass', '-c:v', 'libx264', '-preset', 'fast',
                      '-crf', '16' if args.height == 1080 else '19', '-threads', '3', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(out)]
            with subprocess.Popen(ffmpeg, cwd=tmp, stdin=subprocess.PIPE) as process:
                try:
                    for i in chosen:
                        process.stdin.write(frame(i).tobytes())
                    if end_frames:
                        last_frame = renderer.frame(float(data['terminal_time_s']), data['terminal_qpos'],
                                                     data['terminal_qvel'], 'DONE', '', -1).tobytes()
                        for _ in range(end_frames):
                            process.stdin.write(last_frame)
                finally:
                    process.stdin.close()
                if process.wait():
                    raise RuntimeError('FFmpeg video encoding failed')
        out.with_suffix('.mp4.json').write_text(json.dumps(dict(
            width=renderer.width, height=renderer.height, frames=frame_count, speed=args.speed,
            video_seconds=frame_count / 25, look=args.look, view=args.view,
            recording_sha256=hashlib.sha256(recording.read_bytes()).hexdigest(),
            scene_sha256=hashlib.sha256(scene.read_bytes()).hexdigest(), terminal_hold_frames=end_frames,
        ), indent=2) + '\n')
    finally:
        renderer.close_renderers()


if __name__ == '__main__':
    main()
