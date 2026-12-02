"""World-stable held-wrist reference while Loco supplies horizontal transport.

Do not pass pelvis yaw and vertical gait oscillation into the bottle reference.
Keep the actual carry-start wrist attitude/height and filter horizontal base motion.
"""
import numpy as np


def reference(c, fallback):
    selected = c.candidate.get('world_stable_carry_cans')
    if (not c.candidate.get('world_stable_carry', False)
            or (selected is not None and c.index not in selected)):
        return fallback
    now = float(c.s.data.time)
    body = c.body_frame()
    state = getattr(c,'steady_carry_state',None)
    if not state or state['index']!=c.index or state['phase_start']!=c.phase_start:
        wrist = c.s.held_goals()[c.side_index].copy()
        state = dict(index=c.index,phase_start=c.phase_start,captured_s=now,
                     wrist=wrist.tolist(),origin_xy=body[:2,3].tolist(),
                     filtered_xy=body[:2,3].tolist(),previous_s=now)
        c.steady_carry_state = state
    tau = float(c.candidate.get('steady_carry_xy_tau_s', .12))
    if not 0. <= tau <= .3:
        raise ValueError('Held-wrist XY smoothing must remain within0–0.3s')
    dt = np.clip(now-state['previous_s'],0.,.04)
    alpha = 1. if tau==0 else -np.expm1(-dt/tau)
    filtered = np.asarray(state['filtered_xy'])+alpha*(body[:2,3]-state['filtered_xy'])
    state['filtered_xy'] = filtered.tolist()
    state['previous_s'] = now
    target = np.asarray(state['wrist']).copy()
    target[:2,3] += filtered-state['origin_xy']
    lift = float(c.candidate.get('steady_carry_lift_m',0.))
    if not 0. <= lift <= .02:
        raise ValueError('Carry clearance lift must remain within0–20mm')
    if lift:
        from .geometry import smoothstep
        target[2,3] += lift*smoothstep((now-state['captured_s'])/2.)
    return target
