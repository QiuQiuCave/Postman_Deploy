"""Velocity targets for the loaded DR025 route in the original workcell."""

import numpy as np

from .geometry import rotation_z, smoothstep, wrap_angle


class DR025BoxRoute:
    def __init__(self, world):
        self.world = world
        # Slightly ahead of the 509 final resting point, before Reach lowers.
        world.align_landing = np.array([-.145, 2.064])
        self.reach_act = world.policy.act
        world.policy.act = self.reach_target

    def reach_target(self, data):
        target = self.reach_act(data)
        if self.world.stage in {'REACH_AT_TARGET', 'LOWER_REVERSE', 'OPEN', 'NEAR_CLEAR', 'RETRACT'}:
            # A deeper release starts from a different stance than 509.
            # Keep a margin below the 30 degree physical waist limit.
            target[13] = min(target[13], .505)
        return target

    def lower(self, previous, start, result):
        phase, goals, clock = result
        if previous != 'LOWER_REVERSE' or goals is None:
            return result
        world = self.world
        goals = goals.copy()
        goals[:, 2, 3] -= .022 * smoothstep((world.data.time - start - 5.5) / 4.)
        if world.stage == 'OPEN':
            world.release_anchor = goals.copy()
        return phase, goals, clock

    def body_velocity(self, world_velocity):
        return rotation_z(self.world.base_yaw())[:2, :2].T @ world_velocity

    def heading_error(self, target):
        return wrap_angle(target - self.world.base_yaw())

    def yaw_command(self, error):
        return np.clip(1.8 * error - .25 * self.world.scratch.qvel[5], -.37, .37)

    def command(self, previous):
        w = self.world
        if w.failure:
            return
        age = w.data.time - w.stage_start
        if w.stage == 'WALK_BACK':
            y_error = w.walk_start_position[1] - w.scratch.xpos[w.base, 1]
            velocity = self.body_velocity(np.array([-.115, np.clip(1.6 * y_error, -.09, .09)]))
            w.loco.command[:] = [*velocity * smoothstep(age / 1.2), self.yaw_command(self.heading_error(w.yaw_anchor))]
        elif w.stage == 'STOP_BEFORE_TURN' and previous == 'WALK_BACK':
            w.back_brake_from = np.array([-.115, 0., 0.])
            w.loco.command[:] = w.back_brake_from
        elif w.stage == 'TURN_LOADED':
            error = w.turn_target_yaw - (w.turn_origin_yaw + w.turn_unwrapped)
            forward = .075 * min(1., abs(error) / np.deg2rad(12.))
            w.loco.command[:] = np.array([forward, 0., np.clip(1.8 * error, -.36, .36)]) * smoothstep(age / .9)

    def align(self):
        w = self.world
        row = w.measure()
        w.loaded_guard(row)
        w.guard_inventory()
        age = w.data.time - w.stage_start
        error = w.align_landing - np.asarray(row['crate_position_m'])[:2]
        velocity = w.scratch.qvel[:2]
        distance = np.linalg.norm(error)
        linear = self.body_velocity(1.7 * error - .35 * velocity)
        linear = np.clip(linear, [-.115, -.145], [.145, .145])
        heading = self.heading_error(w.turn_target_yaw)
        if distance < .053:
            linear[:] = 0.
        w.loco.command[:] = [*linear, self.yaw_command(heading) if abs(heading) > np.deg2rad(3.) else 0.]
        settled = distance < .06 and np.linalg.norm(velocity) < .035 and abs(heading) < np.deg2rad(6.)
        if w.stable(settled and age > .8, .5):
            w.loco.command[:] = 0.
            w.enter('ALIGNED_LANDING')
        elif age > 27.:
            w.failure = 'DR025 loaded alignment did not settle at the receiving table'
        return w.stage, w.carry_targets(), w.paused_clock
