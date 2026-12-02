"""Plan one shelf-exit waypoint and one next-pick approach, without an old home stop."""
import numpy as np


def continuing_idle(c):
    """Keep the same unused arm down when the next pickup uses the same hand."""
    if len(c.completed) not in c.candidate.get('keep_idle_down_after_counts', []):
        return None
    next_index = next((i for i in c.pick_order if i not in c.completed), None)
    if next_index is None:
        return None
    next_side = c.candidate.get('can_sides', {}).get(str(next_index), 'left')
    if next_side != c.side:
        return None
    idle = 1-(0 if next_side == 'left' else 1)
    side = ('left', 'right')[idle]
    target = c.candidate.get('natural_idle_joint_q_by_side', {}).get(side)
    return None if target is None else (idle, np.asarray(target, dtype=float))


def return_arm_target(c):
    target = c.initial_empty_arm_q.copy()
    keep = continuing_idle(c)
    if keep is not None:
        idle, q = keep
        q=q.copy()
        q[0] += float(c.candidate.get('same_side_return_idle_shoulder_pitch_delta', 0.))
        target[idle*7:(idle+1)*7] = q
    return target


def return_arm_park(c):
    park = c.initial_empty_park.copy()
    keep = continuing_idle(c)
    if keep is not None:
        idle, _ = keep
        park[idle] = np.linalg.inv(c.body_frame()) @ c.s.held_goals()[idle]
    return park


def hold_continuing_idle(c, command):
    if c.phase != 'BASE_APPROACH':
        return
    keep = continuing_idle(c)
    if keep is None:
        return
    idle, q = keep
    s=c.s; select=slice(idle*7,(idle+1)*7)
    state=getattr(c, 'continuing_idle_approach', None)
    if state is None or state['index'] != c.index:
        state=dict(index=c.index,start=float(s.data.time),q_from=s.scratch.qpos[s.mapping.qpos[14:][select]].copy())
        c.continuing_idle_approach=state
    from .natural_idle import blend
    q=np.asarray(state['q_from'])+blend((float(s.data.time)-state['start'])/3.)*(q-np.asarray(state['q_from']))
    c.ik_q[select] = q
    c.command_q[select] += np.clip(q-c.command_q[select], -.014, .014)
    wanted=c.command_q[select]+s.bias_scale*s.scratch.qfrc_bias[s.mapping.dofs[14:][select]]/s.native.kp[14:][select]
    command[select]=np.clip(wanted,s.model.jnt_range[s.mapping.joints[14:][select],0]+.02,s.model.jnt_range[s.mapping.joints[14:][select],1]-.02)


def begin(controller):
    c = controller
    settings = c.candidate.get('direct_empty_return_by_can')
    if c.phase != 'RETURN' or not settings:
        return False
    next_index = next(i for i in c.pick_order if i not in c.completed)
    if str(next_index) not in settings:
        return False
    config = settings[str(next_index)]
    final = c.s.scratch.xpos[c.s.bottle_bodies[next_index], :2] + np.asarray(config['offset_world'])
    arm_start = c.s.scratch.qpos[c.s.mapping.qpos[14:]].copy()
    c.park = c.initial_empty_park.copy()
    c.ik_q = c.s.scratch.qpos[c.s.mapping.qpos[14:]].copy()
    c.command_q = c.ik_q.copy()
    # Set the first waypoint BEFORE phase entry: BASE_APPROACH snapshots it
    # as the native-Loco hold target during enter().
    c.walk_target = np.array([final[0], config.get('aisle_y', 1.5)])
    c.target_yaw = np.deg2rad(config['heading_deg'])
    c.advance_next_can(approach=True)
    c.target_yaw = np.deg2rad(config['heading_deg'])
    c.repeat_pick_final_target = final.copy()
    c.direct_return_arms = dict(index=next_index, start=float(c.s.data.time),
                                q_from=arm_start.tolist(),
                                q_target=return_arm_target(c).tolist(), duration=6.)
    if c.candidate.get('repeat_approach_pd', False):
        if not np.allclose(c.first_hold_xy, c.base_target, atol=1e-12):
            raise RuntimeError('Direct return approach/hold waypoint mismatch')
    c.milestones.append(dict(time_s=float(c.s.data.time), bottle=next_index,
                             event='direct_empty_return_started',
                             aisle_waypoint=c.base_target.tolist(), next_pick_target=final.tolist(),
                             heading_deg=float(config['heading_deg'])))
    return True


def apply_arms(c, command):
    state = getattr(c, 'direct_return_arms', None)
    if c.phase != 'BASE_APPROACH' or not state or state['index'] != c.index:
        return
    from .natural_idle import blend
    s = c.s
    u = blend((float(s.data.time)-state['start'])/state['duration'])
    start, target = np.asarray(state['q_from']), np.asarray(state['q_target'])
    q = start + u*(target-start)
    c.ik_q = q.copy()
    c.command_q = q.copy()
    wanted = q+s.bias_scale*s.scratch.qfrc_bias[s.mapping.dofs[14:]]/s.native.kp[14:]
    bounded = s.executed[14:]+np.clip(wanted-s.executed[14:], -.014, .014)
    command[:] = np.clip(bounded, s.model.jnt_range[s.mapping.joints[14:],0]+.02,
                         s.model.jnt_range[s.mapping.joints[14:],1]-.02)


def ready(c):
    state = getattr(c, 'direct_return_arms', None)
    if not state or state['index'] != c.index:
        return True
    from .geometry import wrap_angle
    body = c.body_frame()
    yaw = np.arctan2(body[1,0],body[0,0])
    return (float(c.s.data.time)-state['start'] >= state['duration']
            and np.max(abs(c.s.scratch.qpos[c.s.mapping.qpos[14:]]-state['q_target'])) < .05
            and abs(wrap_angle(c.target_yaw-yaw)) < np.deg2rad(5.))


def advance_waypoint(c):
    """Pass the aisle guide without demanding a standing stop there.

    Final pickup stance keeps its existing position, velocity and arm gates.
    """
    state = getattr(c, 'direct_return_arms', None)
    final = getattr(c, 'repeat_pick_final_target', None)
    if (not c.candidate.get('direct_empty_return_flythrough', False)
            or c.phase != 'BASE_APPROACH' or state is None
            or state['index'] != c.index or final is None):
        return
    if np.linalg.norm(c.base_target-c.body_frame()[:2,3]) >= .05:
        return
    c.base_target = np.asarray(final).copy()
    c.walk_target = c.base_target.copy()
    c.repeat_pick_final_target = None
    c.enter('BASE_APPROACH')
    c.milestones.append(dict(time_s=float(c.s.data.time),bottle=c.index,
        event='aisle_guide_passed_without_stop',guide_radius_m=.05,
        final_pick_target=c.base_target.tolist()))


def begin_early_fold(c):
    if not c.candidate.get('early_empty_arm_restore', False) or c.phase != 'RETURN':
        return
    counts = c.candidate.get('early_empty_arm_restore_after_counts')
    if counts is not None and len(c.completed) not in counts:
        return
    state = getattr(c, 'early_return_fold', None)
    if state and state['completed'] == len(c.completed):
        return
    c.early_return_fold = dict(completed=len(c.completed),start=float(c.s.data.time),
        q_from=c.s.scratch.qpos[c.s.mapping.qpos[14:]].tolist(),
        q_target=return_arm_target(c).tolist())
    c.milestones.append(dict(time_s=float(c.s.data.time),bottle=c.index,
        event='empty_arm_restore_during_return',duration_s=6.))


def early_fold_reference(c):
    state=getattr(c,'early_return_fold',None)
    if not state or state['completed'] != len(c.completed):
        return None
    counts=c.candidate.get('early_empty_arm_restore_after_counts')
    if counts is not None and len(c.completed) not in counts:
        return None
    from .natural_idle import blend
    start,target=np.asarray(state['q_from']),np.asarray(state['q_target'])
    age=float(c.s.data.time)-state['start']
    q=start+blend(age/6.)*(target-start)
    keep=continuing_idle(c)
    if keep is not None:
        idle,_=keep;select=slice(idle*7,(idle+1)*7)
        q[select]=start[select]+blend(age/.8)*(target[select]-start[select])
    return q


def apply_early_fold(c, command):
    if c.phase != 'RETURN':
        return
    q=early_fold_reference(c)
    if q is None:
        return
    s=c.s
    c.ik_q=q.copy();c.command_q=q.copy()
    wanted=q+s.bias_scale*s.scratch.qfrc_bias[s.mapping.dofs[14:]]/s.native.kp[14:]
    command[:]=np.clip(s.executed[14:]+np.clip(wanted-s.executed[14:],-.014,.014),
        s.model.jnt_range[s.mapping.joints[14:],0]+.02,s.model.jnt_range[s.mapping.joints[14:],1]-.02)
