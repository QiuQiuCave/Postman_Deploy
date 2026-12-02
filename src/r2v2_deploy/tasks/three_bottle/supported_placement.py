"""Place a tilted held bottle before rotating it upright on real shelf support."""
import numpy as np

from . import geometry


PHASES = {'SHELF_TILTED_RAISE', 'SHELF_TILTED_ACROSS', 'SHELF_TILTED_ALIGN',
          'SHELF_TILTED_LOWER', 'SHELF_SUPPORTED_STAND'}


def axis_rotation(source, target):
    """Minimal rotation between two unit axes; preserve unconstrained axial yaw."""
    cross = np.cross(source, target)
    x, y, z = cross
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    dot = float(np.clip(source @ target, -1., 1.))
    if dot < -.99:
        raise ValueError('Supported placement expects an already upright-side-up bottle')
    return np.eye(3) + skew + skew @ skew / (1. + dot)


def bottom_offset(axis, fallback_direction):
    """Cylinder's lowest rim point relative to its centre (radius20, half-height60mm)."""
    sine = np.linalg.norm(axis[:2])
    direction = axis[:2]/sine if sine > 1e-8 else fallback_direction
    return np.r_[direction*(.02*abs(axis[2])-.06*sine),
                 -.06*abs(axis[2])-.02*sine]


def enter(c, phase, base_enter):
    if phase in {'SHELF_ALIGN', 'SHELF_TILTED_RAISE'} and c.use_initial_recipe() and c.candidate.get('first_supported_uprighting', False):
        phase = 'SHELF_TILTED_RAISE'
        if c.candidate.get('first_skip_redundant_shelf_raise', False):
            gid = c.s.middle_geom
            top = float(c.s.scratch.geom_xpos[gid, 2] + c.s.model.geom_size[gid, 2])
            if c.bottom() > top + .025:
                phase = 'SHELF_TILTED_ACROSS'
    if phase not in PHASES:
        return False
    base_enter(phase)
    obj = c.object_frame().copy()
    wrist = c.from_goal
    gid = c.s.middle_geom
    top = float(c.s.scratch.geom_xpos[gid, 2] + c.s.model.geom_size[gid, 2])
    c.placement_object_from = obj
    c.placement_relation = np.linalg.inv(obj) @ wrist
    c.placement_center = wrist[:3, :3].T @ (obj[:3, 3] - wrist[:3, 3])
    angle = min(np.arccos(np.clip(obj[2, 2], -1., 1.)),
                np.deg2rad(c.candidate.get('first_tilted_keep_angle_deg', 20.)))
    horizontal = obj[:2, 2]
    direction = horizontal / max(np.linalg.norm(horizontal), 1e-12)
    c.placement_axis = (obj[:3, 2].copy()
                        if c.candidate.get('first_tilted_preserve_held_axis', False)
                        else np.r_[direction * np.sin(angle), np.cos(angle)])
    clearance = c.candidate.get('first_tilted_clearance_m')
    if clearance is not None and not .025 <= clearance <= .06:
        raise ValueError('Shelf transfer clearance must remain between25 and60mm')
    travel_z = top + .10 if clearance is None else max(float(obj[2, 3]), top - bottom_offset(c.placement_axis, direction)[2] + clearance)
    c.placement_point = obj[:3, 3].copy()
    if phase == 'SHELF_TILTED_RAISE':
        c.placement_point[2] = max(obj[2, 3], travel_z)
        c.first_transport_tilt_since = None
    elif phase == 'SHELF_TILTED_ACROSS':
        # Cross the rack's front post while still outside its front plane.
        c.placement_point[0] = c.shelf_x
        c.placement_point[2] = travel_z
    elif phase == 'SHELF_TILTED_ALIGN':
        c.placement_point = np.array([c.shelf_x, c.candidate.get('first_tilted_shelf_y', 2.12), travel_z])
        local = c.s.scratch.geom_xmat[gid].reshape(3, 3).T @ (c.placement_point - c.s.scratch.geom_xpos[gid])
        if np.any(np.abs(local[:2]) + .025 > c.s.model.geom_size[gid, :2]):
            c.failure = 'Tilted shelf target outside actual support footprint'
    elif phase == 'SHELF_TILTED_LOWER':
        c.tilted_lower_contact_goal = None
        c.tilted_support_since = None
        contact_angle = np.deg2rad(c.candidate.get('first_tilted_contact_angle_deg',
                                                c.candidate.get('first_tilted_keep_angle_deg', 20.)))
        if not c.candidate.get('first_tilted_preserve_held_axis', False):
            c.placement_axis = np.r_[direction*np.sin(contact_angle), np.cos(contact_angle)]
    else:
        c.supported_object_from = obj
        c.supported_relation = np.linalg.inv(obj) @ wrist
        c.supported_object_goal = obj.copy()
        final_tilt = np.deg2rad(c.candidate.get('supported_final_tilt_deg_by_can',{}).get(
            str(c.index),c.candidate.get('first_supported_final_tilt_deg', 0.)))
        if not 0 <= final_tilt < np.deg2rad(6.):
            raise ValueError('Supported target must remain inside the original 6deg endpoint limit')
        axis = obj[:3, 2]
        direction = axis[:2] / max(np.linalg.norm(axis[:2]), 1e-12)
        final_axis = np.r_[direction*np.sin(final_tilt), np.cos(final_tilt)]
        c.supported_object_goal[:3, :3] = axis_rotation(axis, final_axis) @ obj[:3, :3]
        c.supported_object_goal[:3, 3] = [c.shelf_x, c.candidate.get('first_shelf_y', 2.1125),
                                       top + .06*np.cos(final_tilt) + .02*np.sin(final_tilt)]
        yaw_extra = float(c.candidate.get('supported_yaw_extra_deg_by_can', {}).get(str(c.index), 0.))
        if abs(yaw_extra) > 45:
            raise ValueError('Supported axial adjustment exceeds45deg')
        if yaw_extra:
            # Rotate the held object target smoothly around the shelf normal.
            # This avoids a wrist limit during the same real-contact pivot.
            c.supported_object_goal[:3, :3] = geometry.rotation_z(np.deg2rad(yaw_extra)) @ c.supported_object_goal[:3, :3]
            final_axis = c.supported_object_goal[:3, 2]
        if c.candidate.get('first_supported_contact_pivot', False):
            c.supported_lean_direction = direction
            c.supported_contact_point = obj[:3, 3] + bottom_offset(axis, direction)
            c.supported_contact_point[2] = top
            c.supported_object_goal[:3, 3] = c.supported_contact_point - bottom_offset(final_axis, direction)
            local = c.s.scratch.geom_xmat[gid].reshape(3, 3).T @ (c.supported_object_goal[:3, 3]-c.s.scratch.geom_xpos[gid])
            if np.any(np.abs(local[:2])+.025 > c.s.model.geom_size[gid, :2]):
                c.failure = 'Supported pivot endpoint outside actual shelf footprint'
            c.milestones.append(dict(time_s=float(c.s.data.time), bottle=c.index,
                                     event='planned_supported_pivot', contact_point=c.supported_contact_point.tolist(),
                                     endpoint=c.supported_object_goal[:3, 3].tolist()))
        c.supported_top = top
        c.supported_stable_since = None
    return True


def wrist_target(c, point, axis):
    if c.candidate.get('first_tilted_fixed_grip', False):
        target = c.placement_object_from.copy()
        target[:3, :3] = axis_rotation(c.placement_object_from[:3, 2], axis) @ c.placement_object_from[:3, :3]
        target[:3, 3] = point
        return target @ c.placement_relation
    obj = c.object_frame()
    actual = c.s.held_goals()[c.side_index]
    target = actual.copy()
    target[:3, :3] = axis_rotation(obj[:3, 2], axis) @ actual[:3, :3]
    target[:3, 3] = point - target[:3, :3] @ c.placement_center
    return target


def decision(c):
    if c.phase not in PHASES:
        return False
    phase = c.phase
    now = float(c.s.data.time)
    age = now - c.phase_start
    goals = np.array([c.body_frame() @ T for T in c.park])
    actual = c.s.held_goals()[c.side_index]
    row = c.s.dual_measure()[c.side_index]
    if phase in {'SHELF_TILTED_RAISE', 'SHELF_TILTED_ACROSS', 'SHELF_TILTED_ALIGN'}:
        duration = c.candidate.get('first_tilted_raise_s', 3.) if phase.endswith('RAISE') else c.candidate.get('first_tilted_translate_s', 2.5)
        blend = geometry.smoothstep(age / duration)
        point = (1-blend)*c.placement_object_from[:3, 3] + blend*c.placement_point
        initial_axis = c.placement_object_from[:3, 2]
        axis = (1-blend)*initial_axis + blend*c.placement_axis
        axis /= np.linalg.norm(axis)
        target = wrist_target(c, point, axis)
        ep = np.linalg.norm(actual[:3, 3] - target[:3, 3])
        er = np.rad2deg(np.arccos(np.clip((np.trace(actual[:3, :3].T @ target[:3, :3])-1)/2, -1., 1.)))
        if age >= duration and ep < .008 and er < 8:
            next_phase = {'SHELF_TILTED_RAISE': 'SHELF_TILTED_ACROSS',
                          'SHELF_TILTED_ACROSS': 'SHELF_TILTED_ALIGN',
                          'SHELF_TILTED_ALIGN': 'SHELF_TILTED_LOWER'}
            c.enter(next_phase[phase])
        elif age > duration+5:
            c.failure = f'Tilted shelf {phase} missed {ep*1000:.1f}mm/{er:.1f}deg'
    elif phase == 'SHELF_TILTED_LOWER':
        point = c.placement_object_from[:3, 3].copy()
        point[2] -= min(.11, .012*age)
        blend = geometry.smoothstep(age/2.)
        axis = (1-blend)*c.placement_object_from[:3, 2] + blend*c.placement_axis
        axis /= np.linalg.norm(axis)
        target = wrist_target(c, point, axis)
        support = c.s.shelf_support(row) and row['middle_shelf_upward_N'] > .2*.981
        if support:
            if c.tilted_lower_contact_goal is None:
                c.tilted_lower_contact_goal = actual.copy()
            if c.tilted_support_since is None:
                c.tilted_support_since = now
            target = c.tilted_lower_contact_goal.copy()
            if now-c.tilted_support_since > .2:
                c.milestones.append(dict(time_s=now, bottle=c.index, event='tilted_shelf_actual_support',
                                         upward_N=float(row['middle_shelf_upward_N']), tilt_deg=float(row['object_tilt_deg'])))
                c.enter('SHELF_SUPPORTED_STAND')
        else:
            c.tilted_lower_contact_goal = None
            c.tilted_support_since = None
        if age > 12:
            c.failure = 'Tilted shelf lowering did not establish actual load'
    else:
        ref = geometry.mix_transform(c.supported_object_from, c.supported_object_goal, geometry.smoothstep(age/4))
        axis = ref[:3, 2]
        ref[2, 3] = c.supported_top + .06*abs(axis[2]) + .02*np.sqrt(max(0., 1-axis[2]*axis[2]))
        if c.candidate.get('first_supported_contact_pivot', False):
            ref[:3, 3] = c.supported_contact_point - bottom_offset(axis, c.supported_lean_direction)
        # Once the shelf bears the bottle, use the original measured-grip
        # feedback to remove small compliant shifts during the pivot.
        gain = float(c.candidate.get('first_supported_feedback_gain', 1.))
        if not 0 <= gain <= 1:
            raise ValueError('Supported grip feedback gain must be in [0,1]')
        target = geometry.mix_transform(ref @ c.supported_relation,
                                        c.object_feedback(ref), gain)
        error = np.linalg.norm(c.object_frame()[:3, 3]-c.supported_object_goal[:3, 3])
        ep = np.linalg.norm(actual[:3, 3]-target[:3, 3])
        er = np.rad2deg(np.arccos(np.clip((np.trace(actual[:3, :3].T @ target[:3, :3])-1)/2, -1., 1.)))
        good = c.support_good(row, True) and row['object_tilt_deg'] < 6 and error < .006 and ep < .008 and er < 8
        c.supported_stable_since = (now if c.supported_stable_since is None else c.supported_stable_since) if good else None
        if age >= 4 and c.supported_stable_since is not None and now-c.supported_stable_since > .2:
            c.enter('OPEN')
        elif age > 9:
            c.failure = f'Supported uprighting missed {error*1000:.1f}mm/{row["object_tilt_deg"]:.1f}deg'
    goals[c.side_index] = target
    # Continue from this stage's last IK solution rather than the old box-side grasp.
    # The joint limits and the per-decision command slew bound remain in solve_arms.
    c.grasp_q = c.ik_q[c.side_index*7:(c.side_index+1)*7].copy()
    c.send(goals, np.zeros(3))
    return True
