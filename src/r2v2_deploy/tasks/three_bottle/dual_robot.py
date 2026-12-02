"""Fresh two-robot rollout using the 509 box and bottle controllers."""
import json
from pathlib import Path
import time

import mujoco
import numpy as np

from .continuous_bottles import ContinuousBottles
from . import direct_empty_return, dual_shelf, supported_placement
from .dual_scene import BottleView, build_scene, PREFIX, robot_geoms
from .dr025_box import DR025BoxRoute
from .geometry import mix_transform, rotation_z, smoothstep, wrap_angle
from .reach_continuous import ReachBoxWorld, serial
from .workflow import Workflow


# The empty routes converge at the measured 509 post-putdown work pose.
PARK_B = np.array([.80, 1.24])
PARK_A = np.array([-.40, .12])
BOX_STANCE_B = np.array([-.122, 1.419])
ARMS_DOWN = np.array([.25, .12, 0., 1., 0., 0., 0., .25, -.12, 0., 1., 0., 0., 0.])
RELAXED_ARMS = np.array([.10, .12, 0., 1.30, 0., 0., 0., .10, -.12, 0., 1.30, 0., 0., 0.])
UPRIGHT_STANDBY_PITCH = np.deg2rad(9.)
OPENING_STANDBY_PITCH = np.deg2rad(10.)
BOX_LANDING_XY = np.array([-.128, 2.036])
FIRST_SEAT_CLEARANCE_WORLD = np.array([-.003, 0., .018])
FIRST_CLOSE_CENTERING_LOCAL = np.array([-.005, -.018, -.005])
EMPTY_RETURN_WAIST_BIAS_DEG = 2.
# Degrees counterclockwise from world +X.
WAIT_YAW_DEG = 80.3
# Offsets from the first bottle, in the box frame. The planted stance allows
# more space for the left arm when the body is staying in place.
FIRST_PICK_OFFSET = np.array([-.350, -.00666966, 0.])
QUIET_FIRST_PICK_OFFSET = np.array([-.322, -.082, 0.])
FIRST_PICK_YAW_DEG = .10504294
QUIET_FIRST_PICK_YAW_DEG = 5.
FIRST_SEAT_LATERAL_OFFSET = .010
FIRST_CLOSE_LIFT = .011
QUIET_FIRST_CLOSE_LIFT = .006
FIRST_CLOSE_WRIST_SEAT = np.array([.002, -.002, .002])
# Later pickup poses use the same bottle-relative frame. The right-hand
# approach starts farther back to leave room for the hip during stance drift.
REPEAT_PICK_STANCES = {
    2: ([-.326, -.058, 0.], .8),
    1: ([-.410, -.031, 0.], 26.3),
}
QUIET_THIRD_PICK_STANCE = ([-.394, -.045, 0.], 24.)
STATIONARY_PICK = {
    'REST_IDLE_ARM', 'PREPARE_ABOVE', 'TILT_DOWN', 'DESCEND', 'SEAT_OPEN',
    'CLOSE', 'PROBE', 'EXTRACT',
}


def standing_command(world, target):
    """Use small balance corrections below the normal walking commands."""
    data = world.scratch
    body = data.xmat[world.base].reshape(3, 3)
    error = target - data.xpos[world.base, :2]
    linear = body[:2, :2].T @ (.6 * error - .08 * data.qvel[:2])
    return np.r_[np.clip(linear, -.025, .025), 0.]


def configure_box(world, launch, output):
    """Apply the box-only settings from the versioned 509 launcher."""
    world.path.home[:, 2] += launch['home_lift']
    shift = (launch['width'] - .36) / 2
    world.path.targets[:, 0, 1, 3] += shift
    world.path.targets[:, 1, 1, 3] -= shift
    world.stop_after_box = True
    world.placement_mode = 'reach'
    world.outdir = output
    world.destination_top = launch['destination_top']
    world.middle_height = launch['shelf_top']
    world.shelf_layout['levels'][1] = world.middle_height
    world.destination = np.array([world.scratch.xpos[world.destination_body, 0],
                                  launch['destination_y'], world.destination_top])
    world.lower_retract = launch['lower_retract']
    world.open_clear_left_extra = 0.
    world.open_clear_scale = launch['open_clear_scale']
    world.clearance_blend_s = launch['clearance_blend_s']
    world.carry_compact = launch['carry_compact']
    world.carry_center = True
    world.arm_hold_mix = 0.
    world.arm_mode = 'locked'
    world.hybrid_split = 14
    world.align_landing = None
    world.turn_heading_configured = False
    world.turn_heading_deg = launch['turn_heading_deg']
    world.turn_vx = launch['turn_vx']
    world.turn_ramp_s = launch['turn_ramp_s']
    world.turn_lead_s = 0.
    world.turn_yaw_ramp_s = .6
    world.max_yaw_rate = launch['yaw_cap']
    world.yaw_floor = launch['yaw_floor']
    world.smooth_back_stop = True
    world.test_distance = launch['back_distance']
    world.profile.update(back_distance=world.test_distance, back_speed=launch['back_speed'],
                         acceleration=launch['back_acceleration'], jerk=launch['back_acceleration'])
    world.loco_pitch_deg = launch['carry_pitch_deg']
    world.loco.pose_command[1] = np.deg2rad(world.loco_pitch_deg)


class Waypoint:
    """Continuous position feedback for an empty robot using Loco."""

    def __init__(self, world, target, yaw, speed=.19, yaw_start_deg=4.):
        self.world = world
        self.target = np.asarray(target)
        self.yaw = yaw
        self.speed = speed
        self.yaw_start = np.deg2rad(yaw_start_deg)
        self.translation_command = np.zeros(2)
        self.filtered_velocity = np.zeros(2)
        self.turning = False

    def command(self):
        w = self.world
        data = w.scratch
        rotation = data.xmat[w.base].reshape(3, 3)
        heading = np.arctan2(rotation[1, 0], rotation[0, 0])
        pos = data.xpos[w.base, :2]
        error = self.target - pos
        velocity = data.qvel[:2]
        self.filtered_velocity += .07 * (velocity - self.filtered_velocity)
        linear = 1.5 * error - .32 * velocity
        linear *= min(1., self.speed / max(np.linalg.norm(linear), 1e-9))
        yaw_error = wrap_angle(self.yaw - heading)
        if abs(yaw_error) < np.deg2rad(1.5):
            self.turning = False
        elif abs(yaw_error) > self.yaw_start:
            self.turning = True
        # The native Loco actor has an asymmetric yaw response near zero.
        rate = np.clip(2. * yaw_error - .3 * data.qvel[5], -.10, .10)
        turn = (4. * rate if rate >= 0. else -.48 + 4. * rate) if self.turning else 0.
        wanted = rotation[:2, :2].T @ linear
        self.translation_command += np.clip(wanted - self.translation_command, -.006, .006)
        return np.r_[self.translation_command, turn]

    def arrived(self, tolerance=.055, heading_tolerance=8.):
        w = self.world
        return (np.linalg.norm(w.scratch.xpos[w.base, :2] - self.target) < tolerance
                and np.linalg.norm(self.filtered_velocity) < .035
                and abs(wrap_angle(self.yaw - w.base_yaw())) < np.deg2rad(heading_tolerance))


class EmptyWalk(Waypoint):
    """Apply waypoint commands with independent Loco and parked-arm PD."""

    def __init__(self, world, target, yaw, arm_target, blend_s=0., arm_transition_s=0.):
        super().__init__(world, target, yaw)
        self.arm_target = arm_target.copy()
        self.previous_target = world.executed.copy()
        self.origin = world.scratch.xpos[world.base, :2].copy()
        self.start = float(world.data.time)
        self.blend_s = blend_s
        self.arm_transition_s = arm_transition_s

    def pose_pitch(self):
        return 0.

    def decide(self):
        w = self.world
        w.loco.command[:] = self.command()
        w.loco.pose_command[:] = [.82, self.pose_pitch()]
        w.loco.last_action = ((w.executed[:14] - w.loco.default) / w.loco.scale).astype(np.float32)
        legs = w.loco.act(w.scratch)
        age = float(w.data.time) - self.start
        if self.blend_s:
            fraction = smoothstep(age / self.blend_s)
            legs = (1. - fraction) * self.previous_target[:14] + fraction * legs
            pos = w.scratch.xpos[w.base, :2]
            arm_fraction = smoothstep((np.linalg.norm(pos - self.origin) - .15) / .34)
        else:
            arm_fraction = 1.
        if self.arm_transition_s:
            arm_fraction = smoothstep(age / self.arm_transition_s)
        arms = self.previous_target[14:] + arm_fraction * (self.arm_target - self.previous_target[14:])
        w.executed = np.r_[legs, arms]
        w.native.q_des = w.executed.copy()


class Standby(EmptyWalk):
    """Continue balancing with Loco once the idle robot is out of the aisle."""

    upright = False

    def relax_upright(self, pitch=UPRIGHT_STANDBY_PITCH):
        w = self.world
        self.upright = True
        self.start = float(w.data.time)
        self.from_pitch = float(w.loco.pose_command[1])
        self.target_pitch = pitch
        self.previous_target = w.executed.copy()
        self.arm_target = RELAXED_ARMS.copy()
        self.arm_transition_s = 1.7

    def pose_pitch(self):
        if not self.upright:
            return super().pose_pitch()
        fraction = smoothstep((float(self.world.data.time) - self.start) / 1.2)
        return self.from_pitch + fraction * (self.target_pitch - self.from_pitch)

    def command(self):
        command = standing_command(self.world, self.target)
        yaw_error = wrap_angle(self.yaw - self.world.base_yaw())
        if abs(yaw_error) > np.deg2rad(18.):
            self.turning = True
        elif abs(yaw_error) < np.deg2rad(5.):
            self.turning = False
        if self.turning:
            rate = np.clip(2. * yaw_error - .3 * self.world.scratch.qvel[5], -.10, .10)
            command[2] = 4. * rate if rate >= 0 else -.48 + 4. * rate
        return command


class QuietBoxWorld(ReachBoxWorld):
    """Keep the loaded turn and empty-hand clearance smooth in the dual scene."""

    natural_motion = False

    def loaded_targets(self):
        previous = self.stage
        requested = self.loco.command.copy()
        phase, goals, clock = self._raw_loaded_targets()
        age = self.data.time - self.stage_start
        if self.natural_motion and previous == 'REACH_AT_TARGET' and self.stage == 'LOWER_REVERSE':
            # Keep the receiving position near the verified bottle-pick workspace.
            correction = BOX_LANDING_XY - self.destination[:2]
            correction *= min(1., .06 / max(np.linalg.norm(correction), 1e-9))
            self.lower_retract_offset += correction
            self.destination[:2] += correction
        if self.stage == 'TURN_LOADED' and not self.failure:
            error = self.turn_target_yaw - (self.turn_origin_yaw + self.turn_unwrapped)
            progress = np.rad2deg(self.turn_unwrapped)
            boost = smoothstep((age - 2.75) / .8) * (1. - smoothstep((progress - 6.) / 10.))
            self.loco.command[0] += boost * (.186 - self.loco.command[0])
            self.loco.command[2] += boost * (np.copysign(.33, error) - self.loco.command[2])
        if self.stage == 'STOP_AFTER_TURN' and not self.failure:
            if previous == 'TURN_LOADED':
                self.turn_brake = requested
            self.loco.command[:] = self.turn_brake * (1. - smoothstep(age / .52))
        if previous == 'OPEN' and goals is not None:
            if self.stage == 'OPEN':
                self.open_wrist_targets = goals.copy()
            elif self.stage == 'NEAR_CLEAR':
                self.start_clearance(goals)
        if self.stage == 'NEAR_CLEAR' and hasattr(self, 'clearance_offsets'):
            goals = goals.copy()
            remaining = 1. - smoothstep(age / 1.8)
            for goal, offset in zip(goals, self.clearance_offsets):
                correction = mix_transform(np.eye(4), offset, remaining)
                goal[:3, :3] = correction[:3, :3] @ goal[:3, :3]
                goal[:3, 3] += correction[:3, 3]
            if self.natural_motion:
                clearance = np.array([[-.025, .020, .030], [-.025, -.020, .030]])
                goals[:, :3, 3] += smoothstep(age / 2.5) * (clearance @ self.clear_rotation.T)
        return phase, goals, clock

    def start_clearance(self, anchors):
        # NEAR_CLEAR is entered after the table supports the box and the hands open.
        # Blend to the measured empty wrists instead of jumping to their poses.
        offsets = np.repeat(np.eye(4)[None], 2, axis=0)
        offsets[:, :3, :3] = self.open_wrist_targets[:, :3, :3] @ anchors[:, :3, :3].transpose(0, 2, 1)
        offsets[:, :3, 3] = self.open_wrist_targets[:, :3, 3] - anchors[:, :3, 3]
        distances = np.linalg.norm(offsets[:, :3, 3], axis=1)
        angles = np.rad2deg(np.arccos(np.clip((np.trace(offsets[:, :3, :3], axis1=1, axis2=2) - 1.) / 2., -1., 1.)))
        if max(distances) > .05 or max(angles) > 8.:
            raise ValueError('Empty-hand clearance exceeds the 50 mm / 8° reference bridge')
        self.clearance_offsets = offsets
        self.event('continuous_release_clearance_reference', dict(
            translation_mm=(distances * 1000.).tolist(), angle_deg=angles.tolist(), duration_s=1.8, reach_arms=True))


class DR025BoxWorld(QuietBoxWorld):
    def loaded_targets(self):
        previous = self.stage
        start = self.stage_start
        result = super().loaded_targets()
        self.dr025_route.command(previous)
        return self.dr025_route.lower(previous, start, result)

    def align_landing_targets(self):
        return self.dr025_route.align()


class DualBottleController(ContinuousBottles):
    """Settle B at the pickup poses and seat each grip against the live can."""

    quiet_first_pick_offset = QUIET_FIRST_PICK_OFFSET
    quiet_first_pick_heading = QUIET_FIRST_PICK_YAW_DEG
    quiet_first_pick_max_y = None
    quiet_first_brake_distance = .09
    quiet_first_arrival = .065, 6., .5
    quiet_first_seat_clearance = FIRST_SEAT_CLEARANCE_WORLD
    repeat_pick_stances = REPEAT_PICK_STANCES
    quiet_third_pick_stance = QUIET_THIRD_PICK_STANCE
    repeat_wall_clearance = {}
    second_seat_min_age = 2.35
    second_seat_max_tilt_deg = 2.

    def __init__(self, world, candidate, output):
        self.quiet_stance = candidate.get('quiet_stance', False)
        self.natural_motion = candidate.get('natural_motion', False)
        super().__init__(world, candidate, output)
        if self.quiet_stance:
            self.clear_arm_target[7:] = candidate['natural_idle_joint_q_by_side']['right']
            self.candidate['natural_idle_direct_lowering'] = True

    def post_acquire_grip_delta(self):
        delta = super().post_acquire_grip_delta()
        if self.index == 2 and getattr(self, 'second_shelf_grip', False):
            delta += [.015, .040, 0., 0., .025, .025]
        return delta

    def base_hold_command(self, command):
        if (self.quiet_stance and not self.completed and self.phase in dual_shelf.STANDING_PHASES
                and hasattr(self, 'shelf_park_xy')):
            return standing_command(self.s, self.shelf_park_xy)
        if (self.phase == 'BASE_APPROACH' and getattr(self, 'pick_waypoint_index', None) == self.index
                and getattr(self, 'repeat_pick_final_target', None) is None):
            return command
        requested = super().base_hold_command(command)
        if not self.quiet_stance or self.phase not in STATIONARY_PICK or not np.any(requested):
            return requested
        body = self.body_frame()
        distance = np.linalg.norm(self.first_hold_xy - body[:2, 3])
        heading = abs(wrap_angle(self.first_hold_yaw - self.s.base_yaw()))
        if distance < .018 and heading < np.deg2rad(2.5) and np.linalg.norm(self.s.scratch.qvel[:2]) < .045:
            return standing_command(self.s, self.first_hold_xy)
        return requested

    def standing_pitch(self):
        if self.phase in {'FIRST_CRADLE_TRIM', 'THIRD_TABLE_CLEAR'}:
            return float(self.candidate['first_loco_pitch'])
        return super().standing_pitch()

    def torso_command(self, targets):
        targets = super().torso_command(targets)
        if self.natural_motion and self.phase == 'RETURN' and len(self.completed) == 2:
            age = float(self.s.data.time) - self.phase_start
            fraction = smoothstep(age / .65) * (1. - smoothstep((age - 2.2) / 1.2))
            correction = np.deg2rad(fraction * EMPTY_RETURN_WAIST_BIAS_DEG)
            lo, hi = self.s.model.jnt_range[self.s.mapping.joints[13]]
            targets[13] = np.clip(targets[13] + correction, lo + .025, hi - .025)
        return targets

    def walk(self, target):
        now = float(self.s.data.time)
        if self.quiet_stance and self.phase == 'RETURN':
            if len(self.completed) == 2 and not self.third_empty_table_cleared:
                # Back out before crossing the table corner with the folding right hand.
                clear_y = 1.62
                body_xy = self.body_frame()[:2, 3]
                if body_xy[1] > clear_y:
                    if self.third_empty_exit_waypoint is None:
                        self.third_empty_exit_waypoint = Waypoint(
                            self.s, [body_xy[0], clear_y - .025], self.s.base_yaw(), speed=.105,
                        )
                    command = self.third_empty_exit_waypoint.command()
                    return command * smoothstep((now - self.phase_start) / .48), False
                self.third_empty_table_cleared = True
            if self.empty_return_waypoint is None:
                first_return = len(self.completed) == 1
                heading = np.deg2rad(80.) if first_return else self.target_yaw
                speed = .11 if first_return else .13
                self.empty_return_waypoint = Waypoint(self.s, target.copy(), heading, speed=speed)
            route = self.empty_return_waypoint
            command = route.command() * smoothstep((now - self.phase_start) / .7)
            return command, route.arrived(tolerance=.05, heading_tolerance=8.)
        if (self.phase != 'WALK_TO_SHELF' or not self.completed
                or getattr(self, 'loaded_exit_pending', False) or now - self.phase_start < 15.):
            return super().walk(target)
        route = getattr(self, 'loaded_approach_route', None)
        if route is None or not np.array_equal(route.target, target):
            # The left wrist can enter the rack from the measured 509 shelf
            # heading. Avoid a large corrective turn just before lowering.
            yaw = self.target_yaw
            if self.index == 2:
                yaw = np.clip(self.s.base_yaw(), *np.deg2rad([85., 96.]))
            route = Waypoint(self.s, target.copy(), yaw, speed=.08, yaw_start_deg=6.)
            self.loaded_approach_route = route
            self.stable_since = None
        command = route.command()
        if route.arrived(tolerance=.042, heading_tolerance=9.):
            self.stable_since = now if self.stable_since is None else self.stable_since
        else:
            self.stable_since = None
        return command, self.stable_since is not None and now - self.stable_since > .7

    def begin_first_trim(self, phase, desired_deg, max_delta_deg):
        if self.quiet_stance:
            max_delta_deg = min(max_delta_deg, 18.)
        can = self.object_frame()
        up = can[:3, 2]
        tilt = np.arccos(np.clip(up[2], -1., 1.))
        angle = max(np.deg2rad(desired_deg), tilt - np.deg2rad(max_delta_deg))
        horizontal = up[:2] / max(np.linalg.norm(up[:2]), 1e-9)
        desired = np.r_[horizontal * np.sin(angle), np.cos(angle)]
        delta = supported_placement.axis_rotation(up, desired)
        self.trim_from = self.s.held_goals()[self.side_index].copy()
        self.trim_to = self.trim_from.copy()
        self.trim_to[:3, :3] = delta @ self.trim_from[:3, :3]
        self.trim_to[:3, 3] = can[:3, 3] + delta @ (self.trim_from[:3, 3] - can[:3, 3])
        super().enter(phase)

    def enter(self, phase):
        if self.quiet_stance and not self.completed and phase == 'TILT_DOWN':
            reference = self.candidate['quiet_first_seat_reference']
            pose = reference['pose']
            crate = self.s.scratch.xmat[self.s.crate_body].reshape(3, 3)
            yaw = np.arctan2(crate[1, 0], crate[0, 0])
            rotation = rotation_z(yaw - reference['crate_yaw_rad']) @ pose['rotation']
            self.candidate['preclose_open_seat_pose_by_can'][str(self.index)] = {
                **pose, 'rotation': rotation.tolist(),
            }
        if phase == 'UPRIGHT' and not self.completed and self.acquired:
            if self.object_frame()[2, 2] < np.cos(np.deg2rad(28.)):
                self.begin_first_trim('FIRST_CRADLE_TRIM', desired_deg=16., max_delta_deg=16.)
                return
        if phase == 'SHELF_ALIGN' and self.index == 2 and self.acquired:
            self.second_shelf_grip = True
            self.post_acquire_grip()
        if self.index == 2 and phase in {'SHELF_ALIGN', 'SHELF_TILTED_ACROSS', 'SHELF_TILTED_ALIGN'}:
            clearance = self.candidate['first_tilted_clearance_m']
            self.candidate['first_tilted_clearance_m'] = .037
            try:
                super().enter(phase)
            finally:
                self.candidate['first_tilted_clearance_m'] = clearance
            return
        super().enter(phase)
        if self.natural_motion and not self.completed and phase == 'TILT_DOWN' and self.phase == 'TILT_DOWN':
            # Clear the rim before closing around the bottle in the current stance.
            seat = self.candidate['preclose_open_seat_pose_by_can'][str(self.index)]
            rotation = np.asarray(seat['rotation'])
            seat['can_in_wrist'] = (np.asarray(seat['can_in_wrist']) - rotation.T @ self.quiet_first_seat_clearance).tolist()
        if self.quiet_stance and phase == 'RETURN':
            self.empty_return_waypoint = None
            if len(self.completed) == 2:
                self.third_empty_table_cleared = False
                self.third_empty_exit_waypoint = None
                # Reuse the successful folded right arm while returning for the last bottle.
                self.initial_empty_arm_q[7:] = self.candidate['idle_tuck_joint_q']
        if self.quiet_stance and not self.completed and self.phase == 'SHELF_SUPPORTED_STAND':
            self.support_height_delta = 0.
            self.measured_support_relation = self.supported_relation.copy()

    def advance_next_can(self, approach=False):
        if self.quiet_stance and len(self.completed) == 2:
            self.candidate['natural_idle_direct_lowering'] = False
        super().advance_next_can(approach)

    def decision(self):
        if not self.natural_motion or self.phase != 'RETURN':
            self._decide()
            return

        age = float(self.s.data.time) - self.phase_start
        if len(self.completed) == 1:
            # Restore the established pickup command before the next phase.
            strength = smoothstep(age / .65) * (1. - smoothstep((age - 4.) / 1.15))
            pitch = self.candidate['return_pitch']
            self.candidate['return_pitch'] = pitch + np.deg2rad(strength * 6.)
            try:
                self._decide()
            finally:
                self.candidate['return_pitch'] = pitch
            return

        s = self.s
        shoulder = 21  # Right shoulder pitch in the body actuator order.
        previous_shoulder = s.executed[shoulder]
        self._decide()
        if len(self.completed) != 2 or self.phase != 'RETURN':
            return
        fold = direct_empty_return.early_fold_reference(self)
        if fold is None:
            return

        # Pull the empty right hand clear of the table while the arm folds.
        # Apply the offset to the fold reference before the existing rate limit.
        clearance = smoothstep((age - .30) / .86) * (1. - smoothstep((age - 4.45) / 1.0))
        gravity = s.bias_scale * s.scratch.qfrc_bias[s.mapping.dofs[shoulder]] / s.native.kp[shoulder]
        target = fold[7] + gravity + .14 * clearance
        lo, hi = s.model.jnt_range[s.mapping.joints[shoulder]]
        command = np.clip(previous_shoulder + np.clip(target - previous_shoulder, -.014, .014), lo + .02, hi - .02)
        s.executed[shoulder] = s.native.q_des[shoulder] = s.policy.q_des[shoulder] = command

    def _decide(self):
        if (self.quiet_stance and self.index == 1 and self.phase == 'BASE_APPROACH'
                and getattr(self, 'pick_waypoint_index', None) != self.index):
            self.park[1] = np.linalg.inv(self.body_frame()) @ self.s.held_goals()[1]
        if self.quiet_stance and not self.completed:
            if self.phase == 'SHELF_TILTED_LOWER':
                if not hasattr(self, 'shelf_park_xy'):
                    self.shelf_park_xy = self.body_frame()[:2, 3].copy()
                dual_shelf.lower(self)
                return
            if self.phase == 'SHELF_SUPPORTED_STAND':
                dual_shelf.pivot(self)
                return
            if self.phase == 'WITHDRAW' and dual_shelf.withdrawal_is_clear(self):
                self.enter('SETTLE')
                return
        if self.quiet_stance and self.phase == 'EMPTY_ARM_CLEAR' and self.ready_after_walk():
            self.enter('BASE_APPROACH')
            return
        if self.quiet_stance and not self.completed and self.phase == 'EXTRACT' and self.finish_first_extraction():
            return
        if self.phase == 'RETURN_REORIENT':
            now = float(self.s.data.time)
            fold = getattr(self, 'early_return_fold', None)
            arms_restored = (self.quiet_stance and fold and fold['completed'] == len(self.completed)
                             and now - fold['start'] >= 6.2)
            if arms_restored or now - self.phase_start > 7.:
                self.settle_empty_return()
                return
        if self.phase == 'FIRST_CRADLE_TRIM':
            self.trim_first_bottle()
            return
        if (not self.completed and self.phase == 'CLOSE' and self.acquired
                and self.held_since is not None and self.s.data.time - self.held_since > .12):
            self.enter('PROBE')
        if (self.phase == 'WALK_TO_SHELF' and self.index == 1 and not getattr(self, 'third_table_clear', False)
                and self.body_frame()[1, 3] > 1.61):
            self.enter('THIRD_TABLE_CLEAR')
            self.clear_wrist_in_base = np.linalg.inv(self.body_frame()) @ self.s.held_goals()[self.side_index]
            self.third_table_clear = True
        if self.phase == 'THIRD_TABLE_CLEAR':
            self.retreat_with_right_bottle()
            return
        if self.completed and self.phase == 'DESCEND' and self.later_seat_approach_ready():
            self.enter('CLOSE')
        if self.phase == 'SEAT_OPEN' and self.seat_ready():
            actual = self.s.held_goals()[self.side_index].copy()
            active_arm = slice(self.side_index * 7, (self.side_index + 1) * 7)
            self.open_seated_index = self.index
            self.open_seat_close_goal = actual
            self.open_seat_close_arm = self.s.scratch.qpos[self.s.mapping.qpos[14:][active_arm]].copy()
            self.enter('CLOSE')
        if self.phase != 'BASE_APPROACH' or getattr(self, 'repeat_pick_final_target', None) is not None:
            super().decision()
            return
        now = float(self.s.data.time)
        body = self.body_frame()
        if getattr(self, 'pick_waypoint_index', None) != self.index:
            box = self.s.scratch.xmat[self.s.crate_body].reshape(3, 3)
            crate_yaw = np.arctan2(box[1, 0], box[0, 0])
            first_offset = self.quiet_first_pick_offset if self.quiet_stance else FIRST_PICK_OFFSET
            first_heading = self.quiet_first_pick_heading if self.quiet_stance else FIRST_PICK_YAW_DEG
            offset, heading = self.repeat_pick_stances.get(self.index, (first_offset, first_heading))
            if self.quiet_stance and self.index == 1:
                offset, heading = self.quiet_third_pick_stance
            crate_axes = rotation_z(crate_yaw)
            target = self.object_frame()[:2, 3] + (crate_axes @ offset)[:2]
            if self.quiet_stance and not self.completed and self.quiet_first_pick_max_y is not None:
                target[1] = min(target[1], self.quiet_first_pick_max_y)
            if self.completed:
                back_wall = self.s.model.geom('crate_back_wall').id
                toward_crate = crate_axes[:2, 0]
                wall = self.s.scratch.geom_xpos[back_wall, :2]
                clearance = (wall - target) @ toward_crate
                # Use the live box wall because the first pickup can move the
                # box a few centimetres along the receiving table.
                target -= max(0., self.repeat_wall_clearance.get(self.index, .147) - clearance) * toward_crate
            yaw = crate_yaw + np.deg2rad(heading)
            if self.quiet_stance and self.index == 1:
                # Leave room for the hip against the fixed front edge of the table.
                table = self.s.model.geom('destination_table_geom').id
                rotation = self.s.scratch.geom_xmat[table].reshape(3, 3)
                half_extent_y = abs(rotation[1]) @ self.s.model.geom_size[table]
                front = self.s.scratch.geom_xpos[table, 1] - half_extent_y
                target[1] = min(target[1], front - .165)
            self.pick_waypoint = Waypoint(self.s, target, yaw, speed=.10, yaw_start_deg=2.5)
            self.pick_waypoint_index = self.index
            self.pick_settled = None
            self.pick_backing = False
            if self.completed:
                self.base_target = target.copy()
                self.target_yaw = yaw
        route = self.pick_waypoint
        command = route.command()
        if (self.quiet_stance and not self.completed
                and np.linalg.norm(route.target - body[:2, 3]) < self.quiet_first_brake_distance):
            if body[1, 3] >= 1.695:
                self.pick_backing = True
            elif body[1, 3] < 1.681:
                self.pick_backing = False
            if self.pick_backing:
                command[:2] = body[:2, :2].T @ [0., -.08]
            elif abs(wrap_angle(route.yaw - self.s.base_yaw())) < np.deg2rad(7.):
                command = standing_command(self.s, route.target)
        self.send(np.array([body @ goal for goal in self.park]), command)
        tolerance, heading, dwell = .028, 2.5, .8
        if self.completed:
            tolerance, heading, dwell = .038, 4., .46
        elif self.quiet_stance:
            tolerance, heading, dwell = self.quiet_first_arrival
        clear_of_table = body[1, 3] < 1.695
        if (route.arrived(tolerance=tolerance, heading_tolerance=heading)
                and clear_of_table and direct_empty_return.ready(self)):
            if self.pick_settled is None:
                self.pick_settled = now
            elif now - self.pick_settled >= dwell:
                key = str(self.index)
                measured_stance = self.quiet_stance and not self.completed
                settled_xy = body[:2, 3] if measured_stance else route.target
                settled_yaw = self.s.base_yaw() if measured_stance else route.yaw
                self.candidate['pick_stance_hold_offset_world_by_can'] = {
                    key: (settled_xy - self.object_frame()[:2, 3]).tolist(),
                }
                self.candidate['pick_stance_hold_heading_deg_by_can'] = {key: float(np.rad2deg(settled_yaw))}
                self.enter('PREPARE_ABOVE')
        else:
            self.pick_settled = None
        if now - self.phase_start > 30.:
            self.failure = f'B could not settle at the pickup pose for bottle {self.index + 1}'

    def ready_after_walk(self):
        """Reuse the posture reached during the approach after it has settled."""
        s = self.s
        actual = s.scratch.qpos[s.mapping.qpos[14:]]
        speed = np.linalg.norm(s.scratch.qvel[s.mapping.dofs[14:]])
        if s.data.time - self.phase_start < .30 or np.max(abs(actual - self.clear_arm_target)) >= .05 or speed >= .20:
            return False
        body_inv = np.linalg.inv(self.body_frame())
        self.park = np.array([body_inv @ wrist for wrist in s.held_goals()])
        self.initial_empty_park = self.park.copy()
        self.initial_empty_arm_q = actual.copy()
        self.ik_q = actual.copy()
        self.command_q = actual.copy()
        self.milestones.append(dict(time_s=float(s.data.time), bottle=self.index,
                                    event='pickup_arm_pose_ready_from_approach'))
        return True

    def settle_empty_return(self):
        """Restore the 509 empty arm posture while damping gait near the aisle waypoint."""
        s = self.s
        now = float(s.data.time)
        if getattr(self, 'return_route_start', None) != self.phase_start:
            self.return_route_start = self.phase_start
            self.return_route = Waypoint(s, self.canonical_waypoint, self.target_yaw, speed=.09)
            self.return_settled = None
            self.milestones.append(dict(time_s=now, bottle=self.index, event='B_empty_return_feedback'))
        target = direct_empty_return.return_arm_target(self)
        actual = s.scratch.qpos[s.mapping.qpos[14:]]
        bias = s.bias_scale * s.scratch.qfrc_bias[s.mapping.dofs[14:]] / s.native.kp[14:]
        s.loco.command[:] = self.return_route.command()
        s.loco.pose_command[:] = [.82, 0.]
        s.loco.last_action = ((s.executed[:14] - s.loco.default) / s.loco.scale).astype(np.float32)
        s.executed = np.r_[s.loco.act(s.scratch), target + bias]
        s.native.q_des = s.executed.copy()
        if self.return_route.arrived(tolerance=.060, heading_tolerance=8.) and np.max(abs(actual - target)) < .05:
            self.return_settled = now if self.return_settled is None else self.return_settled
            if now - self.return_settled > .4:
                self.park = direct_empty_return.return_arm_park(self)
                self.ik_q = actual.copy()
                self.command_q = actual.copy()
                self.advance_next_can(approach=True)
        else:
            self.return_settled = None
        if self.phase == 'RETURN_REORIENT' and now - self.phase_start > 32.:
            self.failure = 'B could not settle at the empty aisle waypoint'

    def lift_goal_override(self, elapsed, duration):
        wrist = super().lift_goal_override(elapsed, duration)
        if wrist is None or self.completed:
            return wrist
        if self.quiet_stance and self.phase == 'DESCEND':
            progress = smoothstep(elapsed / 1.5)
            drift = self.object_frame()[:3, 3] - self.pregrasp_can_position
            wrist[:3, 3] += progress * np.array([.006, -.005, .015])
            wrist[:3, 3] += progress * np.clip(drift, -.012, .012)
            wrist[:3, 3] += progress * np.array([.008, .015, -.002])
        if self.phase == 'CLOSE':
            return self.first_close_target(wrist, elapsed)
        return wrist

    def first_close_target(self, wrist, elapsed):
        progress = smoothstep((elapsed - .25) / 1.3)
        if self.quiet_stance:
            wrist[:3, 3] += wrist[:3, :3] @ FIRST_CLOSE_WRIST_SEAT * progress
            wrist[2, 3] += QUIET_FIRST_CLOSE_LIFT * progress
        else:
            wrist[2, 3] += FIRST_CLOSE_LIFT * progress
        if self.natural_motion:
            wrist[:3, 3] += wrist[:3, :3] @ FIRST_CLOSE_CENTERING_LOCAL * smoothstep((elapsed - .2) / .95)
        return wrist

    def finish_first_extraction(self):
        # Begin uprighting after the bottle clears the rim under a sustained grip.
        now = float(self.s.data.time)
        clearance = self.bottom() - self.rim()
        if (clearance < .072 or not self.acquired or self.held_since is None
                or now - self.held_since <= .35):
            return False
        self.milestones.append(dict(time_s=now, bottle=self.index,
                                    event='actual_single_hand_extraction', rim_clearance_m=clearance, handoffs=0))
        self.begin_first_trim('FIRST_CRADLE_TRIM', desired_deg=16., max_delta_deg=25.)
        return True

    def trim_first_bottle(self):
        """Reduce tilt around the measured bottle centre without disturbing the grip."""
        now = float(self.s.data.time)
        age = now - self.phase_start
        duration = 2.8
        body = self.body_frame()
        goals = np.array([body @ goal for goal in self.park])
        goals[self.side_index] = mix_transform(self.trim_from, self.trim_to, smoothstep(age / duration))
        self.grasp_q = self.ik_q[:7].copy()
        self.send(goals, np.zeros(3))
        settled = age >= duration and self.held_since is not None and now - self.held_since > .2
        if settled:
            angle = np.rad2deg(np.arccos(np.clip(self.object_frame()[2, 2], -1., 1.)))
            if angle < (23. if self.quiet_stance else 24.):
                self.cradled_cans = [*getattr(self, 'cradled_cans', []), self.index]
                self.first_cradle_done = True
                self.enter('UPRIGHT')
                return
            if self.quiet_stance and not getattr(self, 'cradle_corrected', False):
                self.cradle_corrected = True
                # Re-anchor to the held bottle and apply a second bounded 509-style rotation.
                self.begin_first_trim('FIRST_CRADLE_TRIM', desired_deg=15., max_delta_deg=20.)
                return
        if age > 8.:
            self.failure = 'B could not upright the first bottle after clearing the crate'

    def retreat_with_right_bottle(self):
        """Clear the receiving table with the same body pitch and wrist relation."""
        body = self.body_frame()
        age = float(self.s.data.time) - self.phase_start
        goals = np.array([body @ goal for goal in self.park])
        goals[self.side_index] = body @ self.clear_wrist_in_base
        self.grasp_q = self.ik_q[7:].copy()
        velocity = body[:2, :2].T @ np.array([0., -.125 * smoothstep(age / .9)])
        self.send(goals, np.r_[velocity, 0.])
        if body[1, 3] < 1.625 and self.held_since is not None and self.s.data.time - self.held_since > .2:
            self.enter('WALK_TO_SHELF')
        elif age > 10.:
            self.failure = 'B could not back clear of the table with the third bottle'

    def later_seat_approach_ready(self):
        duration = self.candidate['phase_durations_by_can'][str(self.index)]['DESCEND']
        if self.s.data.time - self.phase_start < duration:
            return False
        obj = self.object_frame()
        pose = self.candidate['preclose_open_seat_pose_by_can'][str(self.index)]
        target = obj[:3, 3] - np.asarray(pose['rotation']) @ pose['can_in_wrist']
        return (obj[2, 2] > np.cos(np.deg2rad(5.))
                and np.linalg.norm(self.s.held_goals()[self.side_index, :3, 3] - target) < .024)

    def seat_ready(self):
        # Use the live can-to-wrist relation once the open hand has settled.
        # A rocked can can settle slightly away from its earlier world target.
        if self.s.data.time - self.phase_start < 2. or self.commands[self.side_index]:
            return False
        if self.quiet_stance and not self.completed:
            return self.first_seat_ready()
        if self.seat_is_aligned(self.open_seat_target):
            return True
        return self.quiet_stance and self.index == 2 and self.second_seat_ready()

    def first_seat_ready(self):
        """Match the second bottle's hand pose while the first is box-supported."""
        wrist = self.s.held_goals()[self.side_index]
        relation = wrist[:3, :3].T @ (self.object_frame()[:3, 3] - wrist[:3, 3])
        pose = self.candidate['preclose_open_seat_pose_by_can'][str(self.index)]
        angle = np.arccos(np.clip((np.trace(wrist[:3, :3].T @ pose['rotation']) - 1.) / 2., -1., 1.))
        can = self.s.all_bottles()[self.index]
        aligned = np.all(np.abs(relation - pose['can_in_wrist']) < [.010, .009, .010])
        stable = (aligned and angle < np.deg2rad(8.) and can['tilt_deg'] < 3.
                  and can['upward_N']['crate'] > .8 * .981
                  and can['linear_speed_mps'] < .009 and can['angular_speed_radps'] < .10)
        now = float(self.s.data.time)
        since = getattr(self, 'grip_stable_since', None)
        self.grip_stable_since = (now if since is None else since) if stable else None
        return self.grip_stable_since is not None and now - self.grip_stable_since > .30

    def second_seat_ready(self):
        """Accept the measured open grasp on a stationary, box-supported second bottle."""
        now = float(self.s.data.time)
        if now - self.phase_start < self.second_seat_min_age:
            return False
        actual = self.s.held_goals()[self.side_index]
        obj = self.object_frame()
        relation = actual[:3, :3].T @ (obj[:3, 3] - actual[:3, 3])
        reference = self.candidate['preclose_open_seat_pose_by_can']['2']['rotation']
        angle = np.arccos(np.clip((np.trace(actual[:3, :3].T @ reference) - 1.) / 2., -1., 1.))
        inside_grip = np.all((relation > [.120, -.068, -.024]) & (relation < [.136, -.046, -.007]))
        can = self.s.all_bottles()[self.index]
        stable = (inside_grip and angle < np.deg2rad(8.) and can['tilt_deg'] < self.second_seat_max_tilt_deg
                  and can['upward_N']['crate'] > .785 and can['linear_speed_mps'] < .009
                  and can['angular_speed_radps'] < .10)
        since = getattr(self, 'second_stable_seat', None)
        self.second_stable_seat = (now if since is None else since) if stable else None
        return self.second_stable_seat is not None and now - self.second_stable_seat > .26

    def seat_is_aligned(self, target):
        actual = self.s.held_goals()[self.side_index]
        pose = self.candidate['preclose_open_seat_pose_by_can'][str(self.index)]
        rotation = actual[:3, :3]
        measured = rotation.T @ (self.object_frame()[:3, 3] - actual[:3, 3])
        angle = np.arccos(np.clip((np.trace(rotation.T @ pose['rotation']) - 1.) / 2., -1., 1.))
        if (np.linalg.norm(measured - pose['can_in_wrist']) >= .006 or angle >= np.deg2rad(6.)
                or np.linalg.norm(actual[:3, 3] - target[:3, 3]) >= .025):
            return False
        can = self.s.all_bottles()[self.index]
        return (can['tilt_deg'] < 2. and can['upward_N']['crate'] > .8 * .981
                and can['linear_speed_mps'] < .012 and can['angular_speed_radps'] < .12)


class DR025BottleController(DualBottleController):
    """Retarget measured grasps from the DR025 standing pose."""

    limit_active_ik_seed = True
    quiet_first_pick_offset = np.array([-.307, -.082, 0.])
    quiet_first_pick_heading = 10.5
    quiet_first_pick_max_y = 1.685
    quiet_first_brake_distance = .028
    quiet_first_arrival = .034, 4., .60
    quiet_first_seat_clearance = np.array([-.003, 0., .027])
    repeat_pick_stances = {**REPEAT_PICK_STANCES, 2: ([-.290, -.058, 0.], 2.)}
    repeat_wall_clearance = {2: .115}
    second_seat_min_age = 4.55
    second_seat_max_tilt_deg = 2.5
    quiet_third_pick_stance = ([-.368, -.045, 0.], 24.)
    seat_offsets = {0: (0., 0., 0.), 1: (-.006, -.003, .004), 2: (0., -.002, -.002)}
    close_and_lift_adjustments = {'CLOSE': .007, 'PROBE': .007, 'EXTRACT': -.030}

    def enter(self, phase):
        super().enter(phase)
        if phase != 'TILT_DOWN' or self.index not in self.seat_offsets:
            return
        key = str(self.index)
        measured = self.candidate['dr025_measured_seats'][key]
        rotation = np.asarray(measured['rotation'])
        if self.index != 2:
            crate = self.s.scratch.xmat[self.s.crate_body].reshape(3, 3)
            yaw = np.arctan2(crate[1, 0], crate[0, 0])
            rotation = rotation_z(yaw - measured['crate_yaw_rad']) @ rotation
        relative_position = np.asarray(measured['relative_position']) + self.seat_offsets[self.index]
        self.candidate['preclose_open_seat_pose_by_can'][key].update(
            rotation=rotation.tolist(), can_in_wrist=relative_position.tolist(), arm_prior=measured['arm_q'],
        )

    def lift_goal_override(self, elapsed, duration):
        wrist = super().lift_goal_override(elapsed, duration)
        if wrist is None:
            return wrist
        if self.index == 2 and self.phase in self.close_and_lift_adjustments:
            # Match the measured grip's initial load transfer and avoid extra
            # arm extension once the bottle is well above the crate rim.
            progress = (elapsed - 1.25) / 1.25 if self.phase == 'CLOSE' else elapsed / duration
            wrist[2, 3] += self.close_and_lift_adjustments[self.phase] * smoothstep(progress)
        if self.phase != 'DESCEND' or self.index not in self.seat_offsets:
            return wrist
        if not self.completed:
            fraction = smoothstep(elapsed / 1.5)
            wrist[2, 3] += .027 * fraction
            x, y = np.deg2rad(np.array([5., 6.]) * fraction)
            rx = np.array([[1., 0., 0.], [0., np.cos(x), -np.sin(x)], [0., np.sin(x), np.cos(x)]])
            ry = np.array([[np.cos(y), 0., np.sin(y)], [0., 1., 0.], [-np.sin(y), 0., np.cos(y)]])
            wrist[:3, :3] = wrist[:3, :3] @ rx @ ry
        pose = self.candidate['preclose_open_seat_pose_by_can'][str(self.index)]
        target = np.eye(4)
        target[:3, :3] = pose['rotation']
        clearance = .014 if not self.completed else .015
        target[:3, 3] = self.object_frame()[:3, 3] - target[:3, :3] @ pose['can_in_wrist'] + [0., 0., clearance]
        return mix_transform(wrist, target, smoothstep((elapsed - 1.) / (duration - 1.)))

    def _decide(self):
        self.s.loco.blend_crouch(.14 if self.phase in STATIONARY_PICK | {'FIRST_CRADLE_TRIM'} else 0.)
        if self.index == 1 and self.phase == 'WITHDRAW' and dual_shelf.withdrawal_is_clear(self):
            self.enter('SETTLE')
            return
        if (not self.completed and self.phase == 'CLOSE'
                and self.s.data.time - self.phase_start >= 2.7 and self.first_probe_contact()):
            self.open_seat_close_goal = self.s.held_goals()[self.side_index].copy()
            arm = slice(14 + self.side_index * 7, 21 + self.side_index * 7)
            self.open_seat_close_arm = self.s.scratch.qpos[self.s.mapping.qpos[arm]].copy()
            self.enter('PROBE')
        super()._decide()

    def first_probe_contact(self):
        # Probe verifies the original independent airborne hold. Contact here
        # only selects when to start the existing 35 mm test lift.
        s = self.s
        parts = set()
        force = np.empty(6)
        for i, contact in enumerate(s.scratch.contact):
            if contact.dist > 0 or s.cargo_geom not in contact.geom:
                continue
            geom = int(contact.geom[0] if contact.geom[1] == s.cargo_geom else contact.geom[1])
            name = s.model.geom(geom).name
            if geom not in s.hand_geoms or not name.startswith(self.side + '_'):
                continue
            mujoco.mj_contactForce(s.model, s.scratch, i, force)
            if force[0] > .25:
                fingers = ('thumb', 'index', 'middle', 'ring', 'pinky')
                parts.add(next((part for part in fingers if part in name), 'palm'))
        return ({'thumb', 'palm'} <= parts and len(parts) >= 3
                and s.all_bottles()[self.index]['tilt_deg'] < 12.)


class PhysicalAudit:
    def __init__(self, world):
        m = world.model
        self.a = world.robot
        self.b = robot_geoms(m, m.body(PREFIX + 'base_link').id)
        self.bases = [world.base, m.body(PREFIX + 'base_link').id]
        self.inventory = world.crate_geoms | set(world.bottle_geoms)
        self.fixture_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] in {
            world.source_body, world.destination_body, m.body('storage_rack').id,
        }}
        self.bottles = world.bottle_geoms
        self.min_base_distance_m = float('inf')
        self.min_base_height_m = np.full(2, np.inf)
        self.max_base_tilt_deg = np.zeros(2)
        self.contact_failure = None

    def step(self, world, phase):
        data = world.data
        for k, contact in enumerate(data.contact):
            a, b = contact.geom
            if contact.dist > 0:
                continue
            if (a in self.a and b in self.b) or (b in self.a and a in self.b):
                self.record_contact(world, k, contact)
                return 'Inter-robot contact'
            idle = self.b if phase in ('A_BOX', 'A_RETREAT') else self.a
            if (a in idle and b in self.inventory) or (b in idle and a in self.inventory):
                self.record_contact(world, k, contact)
                return 'Waiting robot contacted the crate or inventory'
            if (a in idle and b in self.fixture_geoms) or (b in idle and a in self.fixture_geoms):
                self.record_contact(world, k, contact)
                return 'Waiting robot contacted a fixture'
            if phase == 'A_RETREAT' and ((a in self.a and b in self.inventory) or (b in self.a and a in self.inventory)):
                self.record_contact(world, k, contact)
                return 'A contacted the released crate or bottles during retreat'
            if phase == 'B_STAGE' and ((a in self.b and b in self.inventory) or (b in self.b and a in self.inventory)):
                self.record_contact(world, k, contact)
                return 'B contacted the inventory before entering its pickup controller'
        positions = data.xpos[self.bases]
        up = data.xmat[self.bases, 8]
        distance = np.linalg.norm(positions[0, :2] - positions[1, :2])
        self.min_base_distance_m = min(self.min_base_distance_m, float(distance))
        self.min_base_height_m = np.minimum(self.min_base_height_m, positions[:, 2])
        self.max_base_tilt_deg = np.maximum(self.max_base_tilt_deg, np.rad2deg(np.arccos(np.clip(up, -1., 1.))))
        if min(positions[:, 2]) < .55 or min(up) < .70:
            return 'Robot lost standing balance'
        return None

    def record_contact(self, world, index, contact):
        force = np.empty(6)
        mujoco.mj_contactForce(world.model, world.data, index, force)
        self.contact_failure = dict(
            time_s=world.data.time, geoms=[world.model.geom(int(g)).name for g in contact.geom],
            distance_m=contact.dist, force_N=np.linalg.norm(force[:3]),
        )

    def bottle_support(self, world):
        """Measure direct shelf force and robot contact from the shared solver."""
        data = world.data
        forces = np.zeros(3)
        contacts = np.zeros(3, dtype=int)
        rack = world.model.geom('rack_level_1').id
        force = np.empty(6)
        for k, c in enumerate(data.contact):
            if c.dist > 0:
                continue
            for i, bottle in enumerate(self.bottles):
                a, b = c.geom
                if bottle not in (a, b):
                    continue
                other = b if a == bottle else a
                if other in self.a or other in self.b:
                    contacts[i] += 1
                if other == rack:
                    mujoco.mj_contactForce(world.model, data, k, force)
                    forces[i] += (1 if b == bottle else -1) * (c.frame.reshape(3, 3).T @ force[:3])[2]
        return forces, contacts


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, default=serial) + '\n')


def run(scene_source: Path, recipe: dict, launch: dict, output: Path, loco_package):
    """Run the two robots from their initial states through all three placements."""
    output.mkdir(parents=True, exist_ok=False)
    scene = output / 'scene.xml'
    build_scene(scene_source, scene)
    a = DR025BoxWorld(scene, initial_base_x=-.3 - launch['initial_backoff'])
    loco_package.install(a)
    configure_box(a, launch, output)
    a.dr025_route = DR025BoxRoute(a)
    a.natural_motion = True
    b = Workflow(scene_path=scene_source, initial_base_x=0.)
    loco_package.install(b)
    b.middle_height = launch['shelf_top']
    b.shelf_layout['levels'][1] = b.middle_height
    view = BottleView(b, a)
    yaw = np.deg2rad(WAIT_YAW_DEG)
    view.spawn(PARK_B, yaw, arms=ARMS_DOWN)
    a.sync()
    tuck = np.r_[recipe['initial_left_tuck_joint_q'], recipe['idle_tuck_joint_q']]
    b.loco.reset(b.scratch, previous_target=b.executed[:14])
    b_idle = Standby(b, PARK_B, yaw, ARMS_DOWN)
    b_idle.relax_upright(OPENING_STANDBY_PITCH)
    b_controller = None
    a_idle = None
    audit = PhysicalAudit(a)
    phase = 'A_BOX'
    events = []
    records = []
    failure = None
    last_second = -1
    stable_since = None
    box_report = None
    shared_placements = []
    started = time.monotonic()
    while not failure and a.data.time < 550.:
        data = a.data
        now = float(data.time)
        tick = a.steps
        phase_name = a.phase if phase == 'A_BOX' else (b_controller.phase if b_controller else phase)
        if int(now) != last_second:
            last_second = int(now)
            write_json(output / 'status.json', dict(time_s=now, phase=phase, detail=phase_name,
                A=data.xpos[a.base], B=data.xpos[audit.bases[1]], elapsed_wall_s=time.monotonic()-started,
                completed_bottles=b_controller.completed if b_controller else []))
        if tick % 20 == 0:
            if phase == 'A_BOX' and a.done:
                raise RuntimeError('Unexpected completed box state at tick start')
            if phase != 'A_BOX':
                a.sync()
                a_idle.decide()
            view.observe()
            b.sync()
            if phase == 'A_RETREAT' and a_idle.arrived():
                stable_since = now if stable_since is None else stable_since
                if now - stable_since >= 1.:
                    row = a.measure()
                    if (row['destination_vertical_N'] < 5.4 or row['crate_speed_mps'] >= .02
                            or row['crate_angular_speed_radps'] >= .15
                            or any(h['active_contact_count'] for h in row['hands'].values())):
                        failure = 'The stationary box did not pass the handover gate'
                        break
                    if any(can['upward_N']['crate'] < .8 * .981 or can['tilt_deg'] >= 8 for can in a.all_bottles()):
                        failure = 'The three bottles were not independently supported in the box at handover'
                        break
                    events.append(dict(event='A_clear_B_released', time_s=now, A=a.scratch.xpos[a.base].copy(),
                                       B=b.scratch.xpos[b.base].copy(), table_support_N=row['destination_vertical_N']))
                    phase = 'B_STAGE'
                    a_idle = Standby(a, a.scratch.xpos[a.base, :2].copy(), a.base_yaw(),
                                     ARMS_DOWN, arm_transition_s=1.7)
                    a_idle.relax_upright()
                    b_wait_arms = np.r_[recipe['initial_left_tuck_joint_q'],
                                       recipe['natural_idle_joint_q_by_side']['right']]
                    b_idle = EmptyWalk(b, BOX_STANCE_B, yaw, b_wait_arms, blend_s=.6)
                    stable_since = None
            elif phase == 'A_RETREAT':
                stable_since = None
            if phase == 'B_STAGE':
                if b_idle.arrived():
                    stable_since = now if stable_since is None else stable_since
                    if now - stable_since >= .55:
                        b_controller = DR025BottleController(b, recipe, output / 'bottles')
                        phase = 'B_BOTTLES'
                        events.append(dict(event='B_at_box_stance', time_s=now,
                                           B=b.scratch.xpos[b.base].copy(), yaw_deg=np.rad2deg(b.base_yaw())))
                else:
                    stable_since = None
                if now - b_idle.start > 45.:
                    failure = 'B could not settle at the 509 box-side stance'
                    break
            if phase == 'A_RETREAT' and now - a_idle.start > 45.:
                failure = 'A could not settle in the pickup-area standby position'
                break
            if b_controller:
                try:
                    b_controller.decision()
                except ValueError as error:
                    failure = f'B controller rejected {b_controller.phase}: {error}'
                    break
                if b_controller.failure:
                    failure = b_controller.failure
                    break
                if len(b_controller.completed) > len(shared_placements):
                    bottle = b_controller.completed[-1]
                    forces, contacts = audit.bottle_support(a)
                    if forces[bottle] <= .8 * .981 or contacts[bottle]:
                        failure = 'B reported a placement without shared-world support and clearance'
                        break
                    shared_placements.append(dict(bottle_index=bottle, time_s=now,
                                                  shelf_upward_N=forces[bottle], robot_contacts=contacts[bottle]))
            else:
                b_idle.decide()
            phase_name = a.phase if phase == 'A_BOX' else (b_controller.phase if b_controller else phase)
            record = (now, data.qpos.copy(), data.qvel.copy(), phase_name, phase,
                      b_controller.index if b_controller else -1)
            if records and now == records[-1][0]:
                records[-1] = record
            else:
                records.append(record)
        else:
            view.observe()
        if tick % 10 == 0:
            for i, side in enumerate(('left', 'right')):
                b.hands.command(side, b_controller.commands[i] if b_controller else 0)
            b.hands.update()
        view.apply()
        b.steps = tick + 1
        if phase == 'A_BOX':
            try:
                a.step()
            except ValueError as error:
                failure = f'A controller rejected {a.stage}: {error}'
                break
            if a.failure:
                failure = a.failure
                break
            if a.done:
                a.sync()
                box_report = a.measure()
                if not (a.box_prefix_finished and a.physical_pickup_verified and a.physical_placement_verified):
                    failure = 'A box controller did not achieve physical pickup and placement'
                    break
                events.append(dict(event='A_box_supported_and_hands_clear', time_s=float(data.time),
                                   table_support_N=box_report['destination_vertical_N']))
                a_idle = EmptyWalk(a, PARK_A, float(a.base_yaw()), tuck, blend_s=2.)
                a.native.q_des = a.executed.copy()
                phase = 'A_RETREAT'
            elif now > 140.:
                failure = 'A box controller timed out'
                break
        else:
            if tick % 10 == 0:
                for side in ('left', 'right'):
                    a.hands.command(side, 0)
                a.hands.update()
            a.native.apply(data)
            a.hands.apply(data)
            mujoco.mj_step(a.model, data)
            a.steps += 1
        failure = audit.step(a, phase)
        if b_controller and a.steps % 10 == 0:
            view.observe()
            b.steps = a.steps
            b.sync()
            b_controller.check()
            failure = failure or b_controller.failure
        if b_controller and b_controller.success:
            break
    view.observe()
    b.sync()
    a.sync()
    forces, contacts = audit.bottle_support(a)
    inventory = a.all_bottles()
    success = bool(b_controller and b_controller.success and b_controller.completed == recipe['pick_order']
                   and np.all(forces > .8 * .981) and not np.any(contacts)
                   and all(can['tilt_deg'] < 8 and can['linear_speed_mps'] < .02
                           and can['angular_speed_radps'] < .15 for can in inventory)
                   and not failure)
    if not success and not failure:
        failure = 'Full-run timeout or shared-world shelf validation failed'
    report = dict(success=success, failure=failure, stage=phase,
        detail=b_controller.phase if b_controller else a.stage, time_s=float(a.data.time),
        wall_s=time.monotonic() - started, events=events,
        quiet_stance=True, natural_motion=True,
        noslip_iterations=int(a.model.opt.noslip_iterations),
        physics_worlds_stepped=1, runtime_state_restores=0,
        box=dict(pickup=a.physical_pickup_verified, placement=a.physical_placement_verified,
                 final=box_report, transitions=a.transitions),
        completed_bottles=b_controller.completed if b_controller else [],
        bottle_milestones=b_controller.milestones if b_controller else [],
        shared_placements=shared_placements,
        final_inventory=inventory, shelf_upward_N=forces, robot_bottle_contacts=contacts,
        A_final_base_xy=a.scratch.xpos[a.base, :2], B_final_base_xy=b.scratch.xpos[b.base, :2],
        min_base_distance_m=audit.min_base_distance_m, min_base_height_m=audit.min_base_height_m,
        max_base_tilt_deg=audit.max_base_tilt_deg)
    report['contact_failure'] = audit.contact_failure
    report['loco_policy_sha256'] = loco_package.policy_sha256
    report['loco_policy_steps'] = [a.loco.policy_steps, b.loco.policy_steps]
    write_json(output / 'report.json', report)
    write_json(output / 'status.json', {k: report[k] for k in ('time_s', 'stage', 'detail', 'failure', 'success')})
    if b_controller:
        write_json(output / 'bottles' / 'metrics.json', b_controller.rows)
    t, q, v, label, owner, index = zip(*records)
    np.savez_compressed(output / 'states_50hz.npz', time_s=t, qpos=q, qvel=v,
                        phase=label, stage=owner, active_can_index=index,
                        terminal_time_s=float(a.data.time), terminal_qpos=a.data.qpos, terminal_qvel=a.data.qvel)
    print(json.dumps({k: report[k] for k in ('success', 'failure', 'stage', 'time_s', 'wall_s')}), flush=True)
    return report
