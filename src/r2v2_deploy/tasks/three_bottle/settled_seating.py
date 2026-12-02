"""One bounded grasp-goal refresh after a bottle settles on the crate bottom.

Keep the declared wrist-to-bottle grasp and the original seating tolerances.
Only the world position of an upright, crate-supported bottle is refreshed.
"""
import numpy as np
from . import geometry


def reset(c):
    c.seat_reanchor_start = None
    c.seat_reanchor_count = 0
    c.seat_object_stable_since = None
    c.seat_initial_target = c.open_seat_target.copy()


def reference(c, default):
    if getattr(c, 'seat_reanchor_start', None) is None:
        return default
    return geometry.mix_transform(c.seat_reanchor_from, c.open_seat_target,
        geometry.smoothstep((float(c.s.data.time)-c.seat_reanchor_start)/.6))


def update(c, actual, ep, er, can_error, tolerance, age):
    if (c.candidate.get('supported_seat_tracking', False)
            and c.index in c.candidate.get('settled_seat_reanchor_cans', [])):
        return track_supported(c, ep, er, age)
    if (c.index not in c.candidate.get('settled_seat_reanchor_cans', [])
            or getattr(c,'seat_reanchor_count',0) or not 2. <= age < 5.
            or ep >= .002 or er >= 2. or can_error <= tolerance):
        return
    now = float(c.s.data.time)
    bottle = next(b for b in c.s.all_bottles() if b['id']==c.index+1)
    strict = c.candidate.get('settled_seat_strict', False)
    stable = (bottle['tilt_deg'] < (.1 if strict else 2.)
              and bottle['linear_speed_mps'] < (.002 if strict else .01)
              and bottle['angular_speed_radps'] < (.02 if strict else .1)
              and bottle['upward_N']['crate'] > (.95 if strict else .8)*.981
              and not c.acquired and c.commands[c.side_index]==0)
    c.seat_object_stable_since = ((now if c.seat_object_stable_since is None
                                  else c.seat_object_stable_since) if stable else None)
    if c.seat_object_stable_since is None or now-c.seat_object_stable_since < (.3 if strict else .2):
        return
    pose = c.candidate['preclose_open_seat_pose_by_can'][str(c.index)]
    target = c.open_seat_target.copy()
    target[:3,3] = c.object_frame()[:3,3]-target[:3,:3]@np.asarray(pose['can_in_wrist'])
    delta = target[:3,3]-c.open_seat_target[:3,3]
    refresh_budget = .01 if strict else .006
    if np.linalg.norm(delta)>refresh_budget or np.linalg.norm(target[:3,3]-c.from_goal[:3,3])>.03:
        c.failure = f'Settled bottle moved beyond finite{refresh_budget*1000:g}mm/total30mm seating budget'
        return
    c.seat_reanchor_from = actual.copy()
    c.seat_reanchor_start = now
    c.seat_reanchor_count = 1
    c.open_seat_target = target
    select = slice(c.side_index*7,(c.side_index+1)*7)
    c.open_seat_prior = c.s.scratch.qpos[c.s.mapping.qpos[14:][select]].copy()
    c.milestones.append(dict(time_s=now,bottle=c.index,event='settled_can_seat_goal_updated',
        delta_mm=(delta*1000).tolist(),crate_support_N=bottle['upward_N']['crate'],
        tilt_deg=bottle['tilt_deg'],same_grasp_centre=True))


def reference_finished(c):
    start = getattr(c,'seat_reanchor_start',None)
    return start is None or float(c.s.data.time)-start>=.6


def track_supported(c, ep, er, age):
    """Bounded filtered translation tracking while the open hand seats a can.

    The can may rock slightly under its own weight. Keep the declared grasp
    relation and wrist direction; only the IK reference follows its centre.
    """
    if not 2. <= age < 5. or ep >= .002 or er >= 2. or c.acquired:
        return
    bottle = next(b for b in c.s.all_bottles() if b['id']==c.index+1)
    if (bottle['tilt_deg'] >= 2. or bottle['upward_N']['crate'] <= .8*.981
            or bottle['linear_speed_mps'] >= .01
            or bottle['angular_speed_radps'] >= .1
            or c.commands[c.side_index] != 0):
        return
    pose = c.candidate['preclose_open_seat_pose_by_can'][str(c.index)]
    target = c.open_seat_target.copy()
    target[:3,3] = c.object_frame()[:3,3]-target[:3,:3]@np.asarray(pose['can_in_wrist'])
    delta = target[:3,3]-c.seat_initial_target[:3,3]
    if np.linalg.norm(delta) > .01 or np.linalg.norm(target[:3,3]-c.from_goal[:3,3]) > .03:
        c.failure = 'Supported seating exceeds finite10mm/total30mm tracking budget'
        return
    c.open_seat_target[:3,3] += (1.-np.exp(-.02/.2))*(target[:3,3]-c.open_seat_target[:3,3])
    if c.seat_reanchor_count == 0:
        c.milestones.append(dict(time_s=float(c.s.data.time),bottle=c.index,
            event='supported_open_seat_tracking_started',tau_s=.2,
            translation_budget_mm=10.,same_grasp_centre=True))
    c.seat_reanchor_count += 1
