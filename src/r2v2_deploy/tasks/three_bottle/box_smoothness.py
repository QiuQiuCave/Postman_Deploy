"""Keep wrist references continuous when supported box release becomes clearance.

Reach still produces every box-arm command.  This finite Cartesian bridge only
removes the reference jump introduced by re-anchoring to measured wrists.
"""
import numpy as np
from . import geometry


def apply(world, result):
    duration = float(getattr(world, 'clearance_blend_s', 0.))
    if not duration or result[1] is None:
        return result
    if not .4 <= duration <= 2.:
        raise ValueError('Clearance reference bridge must last .4 to 2 seconds')
    phase, raw, clock = result
    now = float(world.data.time)
    previous = getattr(world, '_clearance_previous', None)
    if (world.stage == 'NEAR_CLEAR' and previous is not None
            and previous['stage'] == 'OPEN'):
        world._clearance_bridge = dict(start=now, before=previous['goals'].copy(),
                                       after=raw.copy())
        distances = np.linalg.norm(previous['goals'][:, :3, 3]-raw[:, :3, 3], axis=1)
        angles = [np.rad2deg(np.arccos(np.clip((np.trace(a[:3,:3].T@b[:3,:3])-1)/2,-1,1)))
                  for a,b in zip(previous['goals'],raw)]
        if max(distances) > .03 or max(angles) > 8.:
            raise ValueError('Clearance re-anchor exceeds finite30mm/8deg bridge')
        world.event('continuous_release_clearance_reference', dict(
            translation_mm=(distances*1000).tolist(), angle_deg=angles,
            duration_s=duration, reach_arms=True))
    goals = raw.copy()
    bridge = getattr(world, '_clearance_bridge', None)
    if world.stage == 'NEAR_CLEAR' and bridge is not None:
        u = float(np.clip((now-bridge['start'])/duration, 0., 1.))
        remaining = 1.-u*u*u*(10.+u*(-15.+6.*u))
        for i in range(2):
            offset = np.eye(4)
            offset[:3,:3] = bridge['before'][i,:3,:3]@bridge['after'][i,:3,:3].T
            offset[:3,3] = bridge['before'][i,:3,3]-bridge['after'][i,:3,3]
            correction = geometry.mix_transform(np.eye(4),offset,remaining)
            goals[i,:3,:3] = correction[:3,:3]@raw[i,:3,:3]
            goals[i,:3,3] += correction[:3,3]
    world._clearance_previous = dict(stage=world.stage,goals=goals.copy())
    return phase, goals, clock
