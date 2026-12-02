"""Use measured shelf load to finish the first dual-robot transfer."""
import mujoco
import numpy as np

from . import geometry, supported_placement


STANDING_PHASES = {'SHELF_TILTED_LOWER', 'SHELF_SUPPORTED_STAND', 'OPEN', 'WITHDRAW'}


def lower(controller):
    c = controller
    now = float(c.s.data.time)
    age = now - c.phase_start
    row = c.s.dual_measure()[c.side_index]
    load = float(row['middle_shelf_upward_N'])
    supported = c.s.shelf_support(row)
    if not hasattr(c, 'shelf_wrist_fixed'):
        point = c.placement_object_from[:3, 3].copy()
        point[2] -= min(.11, .009 * age)
        progress = geometry.smoothstep(age / 2.)
        axis = (1. - progress) * c.placement_object_from[:3, 2] + progress * c.placement_axis
        axis /= np.linalg.norm(axis)
        target = supported_placement.wrist_target(c, point, axis)
        if supported and load > .16:
            c.shelf_wrist_fixed = target.copy()
            c.shelf_accept_since = None
    else:
        target = c.shelf_wrist_fixed
        target[2, 3] += .02 * np.clip(.004 * (load - .88), -.0035, .010)
        good = supported and .38 < load < 1.55 and row['object_tilt_deg'] < 26.
        c.shelf_accept_since = (now if c.shelf_accept_since is None else c.shelf_accept_since) if good else None
        if c.shelf_accept_since is not None and now - c.shelf_accept_since > .22:
            c.milestones.append(dict(time_s=now, bottle=c.index, event='tilted_shelf_actual_support',
                                     upward_N=load, tilt_deg=float(row['object_tilt_deg'])))
            c.enter('SHELF_SUPPORTED_STAND')
    if age > 15.:
        c.failure = 'First bottle shelf load did not settle'
    send_wrist(c, target)


def pivot(controller):
    c = controller
    row = c.s.dual_measure()[c.side_index]
    obj = c.object_frame()
    current = c.s.held_goals()[c.side_index]
    now = float(c.s.data.time)
    age = now - c.phase_start
    relation = np.linalg.inv(obj) @ current
    c.measured_support_relation = geometry.mix_transform(c.measured_support_relation, relation, .035)
    fraction = geometry.smoothstep(age / 4.5)
    ref = geometry.mix_transform(c.supported_object_from, c.supported_object_goal, fraction)
    ref[:3, 3] = c.supported_contact_point - supported_placement.bottom_offset(ref[:3, 2], c.supported_lean_direction)
    load = float(row['middle_shelf_upward_N'])
    height_rate = np.clip(.0025 * (load - .93), -.003, .005)
    c.support_height_delta = np.clip(c.support_height_delta + .02 * height_rate, -.006, .006)
    ref[2, 3] += c.support_height_delta
    target = ref @ c.measured_support_relation
    wrist_error = np.linalg.norm(current[:3, 3] - target[:3, 3])
    center_error = np.linalg.norm(obj[:3, 3] - c.supported_object_goal[:3, 3])
    rotation_error = np.rad2deg(np.arccos(np.clip((np.trace(current[:3, :3].T @ target[:3, :3]) - 1.) / 2., -1., 1.)))
    good = (c.support_good(row, True) and row['object_tilt_deg'] < 6. and center_error < .006
            and wrist_error < .008 and rotation_error < 8.)
    c.supported_stable_since = (now if c.supported_stable_since is None else c.supported_stable_since) if good else None
    if age >= 4.5 and c.supported_stable_since is not None and now - c.supported_stable_since > .22:
        c.enter('OPEN')
    elif age > 13.:
        c.failure = f'Supported pivot missed {center_error * 1000.:.1f}mm/{row["object_tilt_deg"]:.1f}deg'
    send_wrist(c, target)


def withdrawal_is_clear(controller):
    c = controller
    s = c.s
    now = float(s.data.time)
    if now - c.phase_start < 5.9:
        return False
    rows = s.dual_measure()
    wrist = s.held_goals()[c.side_index]
    traveled = np.linalg.norm(wrist[:3, 3] - c.from_goal[:3, 3])
    if (traveled <= .13 or any(row['active_hand_object_contact_count'] for row in rows)
            or not c.support_good(rows[c.side_index], True)):
        return False
    distance = min(mujoco.mj_geomDistance(s.model, s.scratch, int(geom), int(s.cargo_geom), .2, None)
                   for geom in s.hand_geoms)
    if distance <= .055:
        return False
    c.milestones.append(dict(time_s=now, bottle=c.index, event='measured_empty_withdrawal_complete',
                             minimum_hand_gap_m=float(distance), wrist_retreat_m=float(traveled)))
    return True


def send_wrist(c, target):
    goals = np.array([c.body_frame() @ pose for pose in c.park])
    goals[c.side_index] = target
    c.grasp_q = c.ik_q[:7].copy()
    c.send(goals, np.zeros(3))
