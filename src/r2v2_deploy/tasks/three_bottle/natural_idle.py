"""Optional joint-space resting posture for the hand not carrying a bottle.

The right arm first clears the torso outward, changes elbow extension there,
then returns to the side. This is an actuator reference, never a state write.
"""
import numpy as np


def blend(u):
    u = np.clip(u, 0., 1.)
    return u*u*u*(10. - 15.*u + 6.*u*u)


def transition(start, target, age, duration=8.):
    """Four smooth, zero-end-velocity segments; right elbow clears the torso."""
    start, target = np.asarray(start), np.asarray(target)
    way1 = start.copy()
    way1[8] = -1.
    way2 = way1.copy()
    way2[10:14] = target[10:14]
    way2[9] = target[9]
    way3 = way2.copy()
    way3[7] = target[7]
    points = [start, way1, way2, way3, target]
    boundaries = np.array([0., .25, .625, .75, 1.])*duration
    for i in range(4):
        if age <= boundaries[i+1]:
            u = blend((age-boundaries[i])/(boundaries[i+1]-boundaries[i]))
            q = points[i]+u*(points[i+1]-points[i])
            # Left arm is clear on the direct route at the recorded stance.
            q[:7] = start[:7]+blend(age/duration)*(target[:7]-start[:7])
            return q
    return target.copy()


def staged(controller):
    return bool(controller.candidate.get('natural_idle_staged', False)
                or controller.candidate.get('natural_idle_after_extraction', False))


def active(controller):
    if not controller.candidate.get('natural_idle_joint_q_by_side'):
        return False
    if not staged(controller):
        return True
    state = getattr(controller, 'natural_idle_lower_state', None)
    return bool(state and state['index'] == controller.index)


def hold_idle(controller, command):
    targets = controller.candidate.get('natural_idle_joint_q_by_side')
    if not targets:
        return command
    late = staged(controller)
    state = getattr(controller, 'natural_idle_lower_state', None)
    if late and (not state or state['index'] != controller.index):
        return command
    idle = 1-controller.side_index
    side = ('left', 'right')[idle]
    target = np.asarray(targets[side], dtype=float)
    select = slice(idle*7, (idle+1)*7)
    s = controller.s
    if late and (controller.phase == 'REST_IDLE_ARM'
                 or controller.candidate.get('natural_idle_background_lowering', False)):
        if controller.candidate.get('natural_idle_direct_lowering', False):
            start = np.asarray(state['q_from'])
            u = blend((float(s.data.time)-state['start'])
                      /controller.candidate.get('natural_idle_lower_duration_s',8.))
            target = start+u*(target-start)
        else:
            target = transition_one_arm(np.asarray(state['q_from']), target,
                                    float(s.data.time)-state['start'], side,
                                    duration=controller.candidate.get('natural_idle_lower_duration_s',8.),
                                    clear_pitch=controller.candidate.get('natural_idle_clear_pitch'),
                                    outward_roll=controller.candidate.get('natural_idle_outward_roll',1.))
    joints = s.mapping.joints[14:][select]
    if target.shape != (7,) or np.any(target < s.model.jnt_range[joints,0]+.025) or np.any(target > s.model.jnt_range[joints,1]-.025):
        raise ValueError('Natural idle posture violates original arm joint margins')
    controller.ik_q[select] = target
    controller.command_q[select] += np.clip(target-controller.command_q[select], -.014, .014)
    wanted = controller.command_q[select]+s.bias_scale*s.scratch.qfrc_bias[s.mapping.dofs[14:][select]]/s.native.kp[14:][select]
    command[select] = np.clip(wanted, s.model.jnt_range[joints,0]+.02, s.model.jnt_range[joints,1]-.02)
    return command


def transition_one_arm(start, target, age, side, duration=8., clear_pitch=None, outward_roll=1.):
    start, target = np.asarray(start), np.asarray(target)
    outward = outward_roll if side == 'left' else -outward_roll
    p1 = start.copy(); p1[1] = outward
    if clear_pitch is not None:
        p1[0] = float(clear_pitch)
    p2 = p1.copy(); p2[2:] = target[2:]
    p3 = p2.copy(); p3[0] = target[0]
    points = [start,p1,p2,p3,target]
    boundaries = np.array([0.,.2,.7,.8,1.] if duration>=10 else [0.,.25,.625,.75,1.])*duration
    for i in range(4):
        if age <= boundaries[i+1]:
            u = blend((age-boundaries[i])/(boundaries[i+1]-boundaries[i]))
            return points[i]+u*(points[i+1]-points[i])
    return target.copy()


def update_background_lowering(c):
    """Confirm the idle reference settles before closure, without pausing pickup."""
    if not c.candidate.get('natural_idle_background_lowering', False) or not active(c):
        return False
    if c.index in getattr(c, 'natural_idle_lower_done', []):
        return False
    state = c.natural_idle_lower_state
    age = float(c.s.data.time)-state['start']
    idle = 1-c.side_index
    side = ('left','right')[idle]
    target = np.asarray(c.candidate['natural_idle_joint_q_by_side'][side])
    actual = c.s.scratch.qpos[c.s.mapping.qpos[14:][idle*7:(idle+1)*7]]
    error = float(np.max(abs(actual-target)))
    if age >= c.candidate.get('natural_idle_lower_duration_s',12.) and error < .05:
        c.natural_idle_lower_done = getattr(c,'natural_idle_lower_done',[])+[c.index]
        c.park[idle] = np.linalg.inv(c.body_frame())@c.s.held_goals()[idle]
        c.milestones.append(dict(time_s=float(c.s.data.time),bottle=c.index,
            event='idle_arm_lowered_during_pickup',side=side,joint_error_rad=error))
        return False
    if c.phase in {'CLOSE','SEAT_OPEN','PROBE','EXTRACT'}:
        c.failure = f'Idle arm not settled before closure: {age:.2f}s/{error:.3f}rad'
        return True
    return False
