"""Small smooth idle-arm offsets on top of the original IK arm command.

Physical state, nominal IK, finger commands and Loco inputs are never replaced.
The offset fades out before the next grasp, restoring the original arm command.
"""
import numpy as np

_CARRY_PHASES = {'WALK_TO_SHELF', 'SHELF_TILTED_RAISE', 'SHELF_TILTED_ACROSS',
                 'SHELF_TILTED_ALIGN', 'SHELF_TILTED_LOWER', 'SHELF_SUPPORTED_STAND',
                 'OPEN', 'WITHDRAW', 'SETTLE'}


def blend(age, duration):
    u = float(np.clip(age / duration, 0., 1.))
    return u*u*u*(10.+u*(-15.+6.*u))


def apply_idle_right_offset(controller, arms):
    c = controller
    settings = c.candidate.get('idle_arm_offset_by_can', {}).get(str(c.index))
    if settings is None and c.side == 'left':
        settings = c.candidate.get('idle_right_offset_by_can', {}).get(str(c.index))
    if settings is None:
        return
    idle_index = 1-c.side_index
    arm_select = slice(idle_index*7,(idle_index+1)*7)
    body_select = slice(14+idle_index*7,21+idle_index*7)
    idle_side = ('left','right')[idle_index]
    phase = getattr(c, '_decision_phase', c.phase)
    if phase not in _CARRY_PHASES | {'RETURN', 'RETURN_REORIENT'}:
        return
    now = float(c.s.data.time)
    state = getattr(c, 'idle_right_offset', None)
    if state is None or state['bottle'] != c.index:
        if phase != 'WALK_TO_SHELF':
            return
        delta = np.asarray(settings['delta_rad'], dtype=float)
        duration = float(settings.get('duration_s', 8.))
        return_duration = float(settings.get('return_duration_s', 4.))
        if (delta.shape != (7,) or not np.all(np.isfinite(delta))
                or np.max(abs(delta)) > .25 or not 8. <= duration <= 12.
                or not 4. <= return_duration <= 8.):
            raise ValueError('Idle offset exceeds small posture/time bounds')
        state = dict(bottle=c.index, start_s=now, delta=delta, duration_s=duration,
                     return_start_s=None, return_duration_s=return_duration)
        c.idle_right_offset = state
        c.milestones.append(dict(time_s=now, bottle=c.index,
                                event='idle_right_offset_started', idle_side=idle_side, delta_rad=delta.tolist(),
                                duration_s=duration))
    weight = blend(now-state['start_s'], state['duration_s'])
    restoring = {'RETURN', 'RETURN_REORIENT'}
    if settings.get('restore_on_release', False):
        restoring |= {'OPEN', 'WITHDRAW', 'SETTLE'}
    if phase in restoring:
        if state['return_start_s'] is None:
            state['return_start_s'] = now
            state['return_weight'] = weight
            c.milestones.append(dict(time_s=now, bottle=c.index,
                                    event='idle_right_offset_restore_started',
                                    duration_s=state['return_duration_s']))
        weight = state['return_weight']*(1.-blend(now-state['return_start_s'], state['return_duration_s']))
    wanted = arms[arm_select] + weight*state['delta']
    previous = c.s.executed[body_select]
    # Retain the original arm solver's14mrad/decision limit on the final command.
    limited = previous + np.clip(wanted-previous, -.014, .014)
    bounds = c.s.model.jnt_range[c.s.mapping.joints[body_select]]
    arms[arm_select] = np.clip(limited, bounds[:,0]+.02, bounds[:,1]-.02)
