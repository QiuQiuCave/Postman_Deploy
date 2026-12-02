"""Repeat the verified first pickup from a physically reached empty-hand stance."""

import hashlib
import json
import shutil
from pathlib import Path
import numpy as np
from . import geometry, direct_empty_return
from .natural_delivery import NaturalDelivery
from .idle_right_trajectory import apply_idle_right_offset


class RepeatPickDelivery(NaturalDelivery):
    def __init__(self, world, candidate, output):
        super().__init__(world, candidate, output)
        self.first_approach_target = self.base_target.copy()
        self.initial_empty_park = self.park.copy()
        self.initial_empty_arm_q = world.data.qpos[world.mapping.qpos[14:]].copy()
        self.initial_root_xy = self.initial_base[:2, 3].copy()
        self.next_stance_shift = np.zeros(2)
        shutil.copyfile(__file__, self.output / "repeat_source.py")
        self.repeat_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

    def enter(self, phase):
        if phase in {'RETURN', 'RETURN_REORIENT'} and self.candidate.get('repeat_match_first_torso', False) and not self.candidate.get('repeat_initial_staging', False):
            self.first_stance_yaw = getattr(self, 'first_pick_yaw',
                                           np.deg2rad(self.candidate['repeat_stance_yaw_deg']))
            self.target_yaw = self.first_stance_yaw
        if phase == "RETURN_APPROACH":
            phase = "RETURN_REORIENT"
        if (
            phase == "WALK_TO_SHELF"
            and self.completed
            and not self.candidate.get("repeat_first_recipe", False)
            and (self.phase != "LOADED_CLEAR_TABLE")
        ):
            phase = "LOADED_CLEAR_TABLE"
        super().enter(phase)
        if phase == "LOADED_CLEAR_TABLE":
            self.exit_target = self.body_frame()[:2, 3].copy()
            self.exit_target[1] = {}.get(self.side, 1.7)
            self.exit_brake_start = None
            self.carry_frame = np.linalg.inv(self.body_frame()) @ self.object_frame()
            self.stable_since = None
        if phase == "RETURN":
            next_index = next((i for i in self.pick_order if i not in self.completed))
            self.next_can_delta = (
                self.s.scratch.xpos[self.s.bottle_bodies[next_index], :2]
                - self.first_bottle_position[:2]
            )
            right = self.candidate.get('can_sides', {}).get(str(next_index), 'left') == 'right'
            self.next_stance_shift = np.zeros(2)
            if right:
                self.next_stance_shift[0] = -2.0 * (
                    self.initial_root_xy[0] - self.first_bottle_position[0]
                )
            self.target_yaw = (
                np.pi - self.first_stance_yaw if right else (
                    getattr(self, "initial_empty_yaw", self.first_stance_yaw)
                    if self.candidate.get("repeat_initial_staging", False) else self.first_stance_yaw
                )
            )
            self.canonical_waypoint = (
                self.initial_root_xy + self.next_can_delta + self.next_stance_shift
            )
            offset = self.candidate.get('repeat_canonical_offset_world_by_can', {}).get(str(next_index))
            if offset is not None:
                self.canonical_waypoint = self.s.scratch.xpos[self.s.bottle_bodies[next_index], :2] + np.array(offset)
            heading = self.candidate.get('repeat_canonical_yaw_deg_by_can', {}).get(str(next_index))
            if heading is not None:
                self.target_yaw = np.deg2rad(heading)
            self.walk_target = self.canonical_waypoint.copy()
        if phase == "RETURN_REORIENT":
            self.return_pose_from=self.s.loco.pose_command.copy()
            self.empty_arm_from = self.s.data.qpos[self.s.mapping.qpos[14:]].copy()
            self.stable_since = None
            self.canonical_brake_start = None
            self.canonical_yaw_parked = False
            next_index = next(i for i in self.pick_order if i not in self.completed)
            if next_index in self.candidate.get('return_arrival_hold_cans', []):
                arrival = self.body_frame()
                shift = float(np.linalg.norm(arrival[:2,3]-self.canonical_waypoint))
                if shift > .07:
                    raise ValueError('Arrival hold requires the original65mm return arrival zone')
                previous_target = self.canonical_waypoint.copy()
                self.canonical_waypoint = arrival[:2,3].copy()
                self.target_yaw = float(np.arctan2(arrival[1,0],arrival[0,0]))
                self.milestones.append(dict(time_s=float(self.s.data.time),bottle=self.index,
                    event='empty_return_hold_actual_arrival',original_waypoint=previous_target.tolist(),
                    waypoint=self.canonical_waypoint.tolist(),shift_mm=shift*1000,
                    yaw_deg=float(np.rad2deg(self.target_yaw))))

    def decision(self):
        if self.phase == "LOADED_CLEAR_TABLE":
            now = float(self.s.data.time)
            body = self.body_frame()
            goals = np.array([body @ T for T in self.park])
            wanted = body @ self.carry_frame
            wanted[:3, :3] = geometry.rotation_z(self.upright_yaw)
            goals[self.side_index] = self.object_feedback(wanted)
            error = self.exit_target - body[:2, 3]
            world = np.clip(2.0 * error, -0.16, 0.16)
            heading = np.arctan2(body[1, 0], body[0, 0])
            twist = np.r_[
                body[:2, :2].T @ world,
                np.clip(
                    1.2 * geometry.wrap_angle(self.target_yaw - heading), -0.15, 0.15
                ),
            ]
            if self.exit_brake_start is None and np.linalg.norm(error) < 0.04:
                self.exit_brake_start = now
                self.exit_brake_twist = twist.copy()
            if self.exit_brake_start is not None:
                age = now - self.exit_brake_start
                twist = self.exit_brake_twist * (1.0 - geometry.smoothstep(age / 0.6))
                if age > 1.5 and np.linalg.norm(self.s.scratch.qvel[:2]) < 0.06:
                    self.enter("WALK_TO_SHELF")
            if now - self.phase_start > 20.0:
                self.failure = "Held straight-back table clearance did not settle"
            self.send(goals, twist)
            return
        if self.phase != "RETURN_REORIENT":
            return super().decision()
        s = self.s
        now = float(s.data.time)
        age = now - self.phase_start
        body = self.body_frame()
        next_can = next(i for i in self.pick_order if i not in self.completed)
        if (next_can in self.candidate.get('return_stopped_hold_cans', [])
                and not getattr(self, 'return_stopped_hold_done', False)
                and age > 3.0 and self.canonical_brake_start is not None
                and now-self.canonical_brake_start > 1.8
                and np.linalg.norm(s.scratch.qvel[:2]) < .03
                and abs(s.scratch.qvel[5]) < .05
                and np.linalg.norm(self.canonical_waypoint-body[:2,3]) < .065
                and abs(geometry.wrap_angle(self.target_yaw-np.arctan2(body[1,0],body[0,0]))) < np.deg2rad(5.)):
            # This empty intermediate waypoint is captured after actual braking;
            # the following independent pickup BASE target remains unchanged.
            old = self.canonical_waypoint.copy()
            old_yaw = self.target_yaw
            self.canonical_waypoint = body[:2,3].copy()
            self.target_yaw = float(np.arctan2(body[1,0],body[0,0]))
            self.return_stopped_hold_done = True
            self.milestones.append(dict(time_s=now,bottle=self.index,
                event='empty_return_hold_after_actual_stop',previous_waypoint=old.tolist(),
                waypoint=self.canonical_waypoint.tolist(),shift_mm=float(np.linalg.norm(old-self.canonical_waypoint)*1000),
                previous_yaw_deg=float(np.rad2deg(old_yaw)),yaw_deg=float(np.rad2deg(self.target_yaw))))
        position_error = self.canonical_waypoint - body[:2, 3]
        yaw = np.arctan2(body[1, 0], body[0, 0])
        yaw_error = geometry.wrap_angle(self.target_yaw - yaw)
        next_index = next(i for i in self.pick_order if i not in self.completed)
        xy_control = self.candidate.get('return_reorient_xy_by_can', {}).get(str(next_index), {})
        damping = xy_control.get('damping', self.candidate.get('return_reorient_xy_damping', 0.))
        xy_gain = xy_control.get('gain', self.candidate.get('return_reorient_xy_gain', 8.))
        world = np.clip(xy_gain * position_error - damping*s.scratch.qvel[:2], -0.15, 0.15)
        yaw_gain = self.candidate.get('return_reorient_yaw_gain', 6.)
        yaw_cap = self.candidate.get('return_reorient_yaw_cap', .6)
        yaw_damping = self.candidate.get('return_reorient_yaw_damping', 0.)
        yaw_direction = self.candidate.get('return_reorient_yaw_direction', 1.)
        twist = np.r_[body[:2, :2].T @ world,
                      yaw_direction*np.clip(yaw_gain*yaw_error-yaw_damping*s.scratch.qvel[5], -yaw_cap, yaw_cap)]
        yaw_neutral = self.candidate.get('return_reorient_yaw_neutral')
        if yaw_neutral is not None:
            # Local folded-arm standing calibration, not a global frame sign.
            rate = np.clip(yaw_gain*yaw_error-yaw_damping*s.scratch.qvel[5], -.1, .1)
            calibrated_yaw = np.clip(yaw_neutral + self.candidate.get('return_reorient_yaw_input_scale', 4.)*rate, -.8, .4)
            if rate > 0 and self.candidate.get('return_reorient_separate_positive_branch', False):
                calibrated_yaw = min(.4, self.candidate.get('return_reorient_yaw_input_scale', 4.)*rate)
            twist[2] = calibrated_yaw
        ramp = self.candidate.get('return_reorient_ramp_s', 0.)
        if ramp:
            twist *= geometry.smoothstep(age/ramp)
        brake_heading_deg = self.candidate.get('return_reorient_brake_heading_deg_by_can', {}).get(str(next_index), 4.)
        if not 4. <= brake_heading_deg <= 5.:
            raise ValueError('Return brake heading must remain within final5deg acceptance')
        brake_lead = float(xy_control.get('predictive_brake_s', 0.))
        if not 0. <= brake_lead <= .6:
            raise ValueError('Return brake prediction must remain within .6 seconds')
        distance = float(np.linalg.norm(position_error))
        closing_speed = max(0., float(position_error@s.scratch.qvel[:2])/max(distance,1e-9))
        brake_radius = max(.03,min(.08,brake_lead*closing_speed))
        heading_parked = (not xy_control.get('brake_requires_yaw_parked', False)
                          or self.canonical_yaw_parked)
        if (
            self.canonical_brake_start is None
            and distance < brake_radius and heading_parked
            and (abs(yaw_error) < np.deg2rad(brake_heading_deg))
        ):
            self.canonical_brake_start = now
            self.canonical_brake_twist = twist.copy()
        if self.canonical_brake_start is not None:
            brake_age = now - self.canonical_brake_start
            twist = self.canonical_brake_twist * (
                1.0 - geometry.smoothstep(brake_age / 0.6)
            )
            if brake_age > 3.0 and (
                np.linalg.norm(position_error) > 0.035
                or abs(yaw_error) > np.deg2rad(5.0)
            ):
                self.canonical_brake_start = None
        if yaw_neutral is not None:
            # Continue orientation feedback while translation is braking.
            twist[2] = calibrated_yaw*geometry.smoothstep(age/max(ramp, .02))
            park_angle = self.candidate.get('return_reorient_yaw_park_deg_by_can', {}).get(str(next_index), self.candidate.get('return_reorient_yaw_park_deg'))
            if park_angle is not None:
                if abs(yaw_error) < np.deg2rad(park_angle):
                    self.canonical_yaw_parked = True
                elif abs(yaw_error) > np.deg2rad(self.candidate.get('return_reorient_yaw_unpark_deg_by_can', {}).get(str(next_index), self.candidate.get('return_reorient_yaw_unpark_deg', 4.5))):
                    self.canonical_yaw_parked = False
                if self.canonical_yaw_parked:
                    twist[2] = 0.
        s.loco.command[:] = twist
        next_index = next(i for i in self.pick_order if i not in self.completed)
        continuous_pitch = next_index in self.candidate.get('continuous_pick_pitch_cans', [])
        target_pose = np.array([.82, float(self.candidate['first_loco_pitch']) if continuous_pitch else 0.])
        if not 0. <= target_pose[1] <= .12:
            raise ValueError('Continuous pickup pitch exceeds native posture range')
        s.loco.pose_command[:] = target_pose
        pose_blend=float(self.candidate.get('empty_return_pose_blend_s',0.))
        if pose_blend and direct_empty_return.continuing_idle(self) is not None:
            if not .4<=pose_blend<=2.:
                raise ValueError('Empty-return native pose bridge must last.4–2s')
            s.loco.pose_command[:]=np.asarray(self.return_pose_from)+(target_pose-self.return_pose_from)*geometry.smoothstep(age/pose_blend)
        s.loco.last_action = ((s.executed[:14] - s.loco.default) / s.loco.scale).astype(
            np.float32
        )
        legs = type(s.loco).act(s.loco, s.scratch)
        q = self.empty_arm_from + geometry.smoothstep(age / 3.0) * (
            direct_empty_return.return_arm_target(self) - self.empty_arm_from
        )
        if direct_empty_return.continuing_idle(self) is not None:
            continuous=direct_empty_return.early_fold_reference(self)
            if continuous is not None:
                q=continuous
        arms = (
            q
            + s.bias_scale * s.scratch.qfrc_bias[s.mapping.dofs[14:]] / s.native.kp[14:]
        )
        apply_idle_right_offset(self, arms)
        s.executed = np.r_[legs, arms]
        s.native.q_des = s.executed.copy()
        s.policy.q_des = s.executed.copy()
        good = (
            age > 4.0
            and self.canonical_brake_start is not None
            and (now - self.canonical_brake_start > 1.8)
            and (np.linalg.norm(position_error) < 0.035)
            and (abs(yaw_error) < np.deg2rad(5.0))
            and (np.linalg.norm(s.scratch.qvel[:2]) < 0.06)
            and (
                np.max(
                    abs(s.scratch.qpos[s.mapping.qpos[14:]] - direct_empty_return.return_arm_target(self))
                )
                < 0.05
            )
        )
        self.stable_since = (
            (now if self.stable_since is None else self.stable_since) if good else None
        )
        if self.stable_since is not None and now - self.stable_since > 0.4:
            self.park = direct_empty_return.return_arm_park(self)
            self.ik_q = s.scratch.qpos[s.mapping.qpos[14:]].copy()
            self.command_q = self.ik_q.copy()
            self.walk_target = (
                self.first_approach_target
                + self.next_can_delta
                + self.next_stance_shift
            )
            self.walk_target[1] -= self.candidate.get("later_approach_setback_y", 0.0)
            stance = getattr(self, 'first_pick_offset_crate', self.candidate.get('repeat_can_base_offset_crate'))
            if stance is not None and not self.candidate.get("repeat_initial_staging", False):
                next_index = next(i for i in self.pick_order if i not in self.completed)
                crate = s.scratch.xmat[s.crate_body].reshape(3, 3)
                rotation = geometry.rotation_z(float(np.arctan2(crate[1, 0], crate[0, 0])))
                self.walk_target = s.scratch.xpos[s.bottle_bodies[next_index], :2] + (rotation @ np.array(stance))[:2]
            next_index = next(i for i in self.pick_order if i not in self.completed)
            shift = self.candidate.get('repeat_approach_shift_world_by_can', {}).get(str(next_index))
            if shift is not None:
                self.walk_target += np.array(shift)
            offset = self.candidate.get('repeat_approach_offset_world_by_can', {}).get(str(next_index))
            if offset is not None:
                self.walk_target = s.scratch.xpos[s.bottle_bodies[next_index], :2] + np.array(offset)
            if self.candidate.get('repeat_approach_lateral_first', False):
                self.repeat_pick_final_target = self.walk_target.copy()
                self.walk_target = np.array([self.walk_target[0], body[1, 3]])
            if self.candidate.get("repeat_initial_staging", False):
                self.target_yaw = self.first_approach_yaw
            heading_offset = self.candidate.get('repeat_approach_heading_offset_deg_by_can', {}).get(str(next_index))
            if heading_offset is not None:
                self.target_yaw = self.first_approach_yaw + np.deg2rad(heading_offset)
            heading = self.candidate.get('repeat_approach_yaw_deg_by_can', {}).get(str(next_index))
            if heading is not None:
                self.target_yaw = np.deg2rad(heading)
            self.advance_next_can(approach=True)
        elif age > 25.0:
            self.failure = (
                "Empty-hand canonical stance did not settle before repeat pickup"
            )

    def run(self, duration=300.0):
        report = super().run(duration)
        report.update(
            repeat_source_sha256=self.repeat_sha256,
            return_preparation="Physically restore first empty arm posture and stance, then repeat first approach with actual next-can translation",
        )
        (self.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        return report
