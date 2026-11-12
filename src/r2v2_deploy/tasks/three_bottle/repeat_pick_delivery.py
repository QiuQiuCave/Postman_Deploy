"""Repeat the verified first pickup from a physically reached empty-hand stance."""

import hashlib
import json
import shutil
from pathlib import Path
import numpy as np
from . import geometry
from .natural_delivery import NaturalDelivery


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
        if phase == "RETURN_APPROACH":
            phase = "RETURN_REORIENT"
        if (
            phase == "WALK_TO_SHELF"
            and self.completed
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
            right = False
            self.next_stance_shift = np.zeros(2)
            if right:
                self.next_stance_shift[0] = -2.0 * (
                    self.initial_root_xy[0] - self.first_bottle_position[0]
                )
            self.target_yaw = (
                np.pi - self.first_stance_yaw if right else self.first_stance_yaw
            )
            self.canonical_waypoint = (
                self.initial_root_xy + self.next_can_delta + self.next_stance_shift
            )
            self.walk_target = self.canonical_waypoint.copy()
        if phase == "RETURN_REORIENT":
            self.empty_arm_from = self.s.data.qpos[self.s.mapping.qpos[14:]].copy()
            self.stable_since = None
            self.canonical_brake_start = None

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
        position_error = self.canonical_waypoint - body[:2, 3]
        yaw = np.arctan2(body[1, 0], body[0, 0])
        yaw_error = geometry.wrap_angle(self.target_yaw - yaw)
        world = np.clip(8.0 * position_error, -0.15, 0.15)
        twist = np.r_[body[:2, :2].T @ world, np.clip(6.0 * yaw_error, -0.6, 0.6)]
        if (
            self.canonical_brake_start is None
            and np.linalg.norm(position_error) < 0.03
            and (abs(yaw_error) < np.deg2rad(4.0))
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
        s.loco.command[:] = twist
        s.loco.pose_command[:] = [0.82, 0.0]
        s.loco.last_action = ((s.executed[:14] - s.loco.default) / s.loco.scale).astype(
            np.float32
        )
        legs = type(s.loco).act(s.loco, s.scratch)
        q = self.empty_arm_from + geometry.smoothstep(age / 3.0) * (
            self.initial_empty_arm_q - self.empty_arm_from
        )
        arms = (
            q
            + s.bias_scale * s.scratch.qfrc_bias[s.mapping.dofs[14:]] / s.native.kp[14:]
        )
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
                    abs(s.scratch.qpos[s.mapping.qpos[14:]] - self.initial_empty_arm_q)
                )
                < 0.05
            )
        )
        self.stable_since = (
            (now if self.stable_since is None else self.stable_since) if good else None
        )
        if self.stable_since is not None and now - self.stable_since > 0.4:
            self.park = self.initial_empty_park.copy()
            self.ik_q = s.scratch.qpos[s.mapping.qpos[14:]].copy()
            self.command_q = self.ik_q.copy()
            self.walk_target = (
                self.first_approach_target
                + self.next_can_delta
                + self.next_stance_shift
            )
            self.walk_target[1] -= self.candidate.get("later_approach_setback_y", 0.0)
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
