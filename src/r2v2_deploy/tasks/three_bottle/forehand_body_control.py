"""Loco commands,waist posture,and arm PD command composition."""

import hashlib
import shutil
import json
from pathlib import Path
import mujoco
import numpy as np
from . import geometry
from .forehand_phases import PICK_PHASES


def torso_command(self, legs):
    standing = self.phase in PICK_PHASES - {"BASE_APPROACH"} | {
        "GRASP_SETTLE",
        "UPRIGHT",
        "CARRY_RETRACT",
    }
    slots = np.array([12, 13])
    if self.standing_torso_reference() and standing:
        s = self.s
        ids = s.mapping.joints[slots]
        pos = s.mapping.qpos[slots]
        dofs = s.mapping.dofs[slots]
        body = s.model.jnt_bodyid[s.mapping.joints[13]]
        self.ik.qpos[:] = s.scratch.qpos
        q = s.scratch.qpos[pos].copy()
        target = np.empty(4)
        mujoco.mju_mat2Quat(target, np.array(self.standing_torso_reference()).ravel())
        lo = s.model.jnt_range[ids, 0] + 0.025
        hi = s.model.jnt_range[ids, 1] - 0.025
        jp = np.zeros((3, s.model.nv))
        jr = jp.copy()
        for _ in range(8):
            self.ik.qpos[pos] = q
            mujoco.mj_kinematics(s.model, self.ik)
            mujoco.mj_comPos(s.model, self.ik)
            error = geometry.rotation_error(target, self.ik.xquat[body])
            mujoco.mj_jacBody(s.model, self.ik, jp, jr, body)
            q += geometry.bounded_step(
                jr[:, dofs],
                error,
                0.01,
                np.zeros(len(slots)),
                np.maximum(lo - q, -0.1),
                np.minimum(hi - q, 0.1),
            )
            q = np.clip(q, lo, hi)
        if not getattr(self, "torso_servo_active", False):
            self.torso_command_q = s.scratch.qpos[pos].copy()
        self.torso_command_q += np.clip(q - self.torso_command_q, -0.004, 0.004)
        legs[slots] = np.clip(
            self.torso_command_q
            + s.bias_scale * s.scratch.qfrc_bias[dofs] / s.native.kp[slots],
            lo,
            hi,
        )
        self.torso_servo_active = True
        self.torso_release_start = None
        return legs
    if getattr(self, "torso_servo_active", False):
        self.torso_servo_active = False
        self.torso_release_start = float(self.s.data.time)
        self.torso_release_from = self.s.executed[slots].copy()
    if getattr(self, "torso_release_start", None) is not None:
        fraction = geometry.smoothstep(
            (float(self.s.data.time) - self.torso_release_start) / 2.0
        )
        legs[slots] = (
            self.torso_release_from * (1.0 - fraction) + legs[slots] * fraction
        )
        if fraction >= 1.0:
            self.torso_release_start = None
    if not True:
        return legs
    if not self.completed and (not False):
        return legs
    if self.phase in {"RETURN", "RETURN_APPROACH"}:
        self.waist_command = float(legs[12])
        return legs
    if self.phase in {"UPRIGHT", "CARRY_RETRACT"}:
        legs[12] = self.waist_command
        return legs
    active_pick = self.phase in PICK_PHASES
    if self.phase == "BASE_APPROACH":
        active_pick = False
    if active_pick:
        yaw = float(np.arctan2(self.body_frame()[1, 0], self.body_frame()[0, 0]))
        reference_yaw = self.first_stance_yaw
        bias = self.candidate.get("pick_torso_bias", -0.12)
        limit = self.candidate.get("pick_torso_limit", 0.35)
        if (
            self.phase == "EXTRACT"
            and float(self.s.data.time) - self.phase_start > 1e-08
        ):
            limit = self.candidate.get("extract_torso_limit", limit)
            bias = {}.get(self.side, bias)
        wanted = (
            np.clip(
                geometry.wrap_angle(reference_yaw - yaw)
                + bias * (1 if self.side == "left" else -1),
                -limit,
                limit,
            )
            + self.s.bias_scale
            * self.s.scratch.qfrc_bias[self.s.mapping.dofs[12]]
            / self.s.native.kp[12]
        )
    else:
        wanted = float(legs[12])
    self.waist_command += np.clip(wanted - self.waist_command, -0.002, 0.002)
    legs[12] = self.waist_command
    return legs


def send(self, goals, twist):
    s = self.s
    elapsed = float(s.data.time) - self.phase_start
    if (
        self.completed
        and self.phase == "WALK_TO_SHELF"
        and (getattr(self, "idle_tuck_start", None) is None)
        and hasattr(self, "idle_tuck_target")
    ):
        self.idle_tuck_start = float(s.data.time)
        idle_slice = slice((1 - self.side_index) * 7, (2 - self.side_index) * 7)
        self.idle_tuck_joint_from = s.scratch.qpos[
            s.mapping.qpos[14:][idle_slice]
        ].copy()
    if getattr(self, "idle_tuck_start", None) is not None:
        idle_index = 1 - self.side_index
        fraction = geometry.smoothstep(
            (float(s.data.time) - self.idle_tuck_start) / 3.0
        )
        self.park[idle_index] = geometry.mix_transform(
            self.idle_tuck_from, self.idle_tuck_target, fraction
        )
        goals[idle_index] = self.body_frame() @ self.park[idle_index]
    hold_later = False
    hold_stance = self.completed and hold_later
    if (
        hold_stance
        and hasattr(self, "later_stance_target")
        and (
            self.phase
            in PICK_PHASES - {"BASE_APPROACH"}
            | {"GRASP_SETTLE", "UPRIGHT", "CARRY_RETRACT"}
        )
    ):
        body = self.body_frame()
        heading = np.arctan2(body[1, 0], body[0, 0])
        world = np.clip(
            3.0 * (self.later_stance_target - body[:2, 3]) - 0.0 * s.scratch.qvel[:2],
            -0.18,
            0.18,
        )
        yaw_error = geometry.wrap_angle(self.later_stance_yaw - heading)
        yaw_rate = np.clip(6.0 * yaw_error - 0.0 * s.scratch.qvel[5], -0.6, 0.6)
        twist = np.r_[body[:2, :2].T @ world, yaw_rate]
        if hasattr(self, "adjust_standing_twist"):
            twist = self.adjust_standing_twist(twist)
    s.loco.command[:] = twist
    height = 0.82
    pick_height = self.pick_height()
    if self.completed and self.phase in PICK_PHASES:
        height = pick_height
    if self.completed and self.phase == "RETURN_APPROACH":
        height = 0.82 + (pick_height - 0.82) * geometry.smoothstep(elapsed / 1.2)
    elif self.completed and self.phase == "UPRIGHT":
        height = 0.82 + (pick_height - 0.82) * (1 - geometry.smoothstep(elapsed / 2.0))
    crouch = False
    if self.completed and crouch and (self.phase not in {"RETURN", "RETURN_APPROACH"}):
        low_height = pick_height
        if not hasattr(self, "loaded_raise_start"):
            self.loaded_raise_start = None
        if (
            self.phase in {"CLEAR_BEFORE_UPRIGHT", "WALK_TO_SHELF"}
            and self.body_frame()[1, 3] < self.candidate.get("table_clear_base_y", 1.84)
            and (self.loaded_raise_start is None)
        ):
            self.loaded_raise_start = float(s.data.time)
        fraction = (
            0.0
            if self.loaded_raise_start is None
            else geometry.smoothstep(
                (float(s.data.time) - self.loaded_raise_start) / 2.0
            )
        )
        height = low_height + (0.82 - low_height) * fraction
    s.loco.pose_command[:] = [
        height,
        self.candidate.get("return_pitch", 0.12)
        if self.phase == "RETURN"
        else self.candidate.get("return_pitch", 0.12)
        * (1 - geometry.smoothstep((float(s.data.time) - self.phase_start) / 1.2))
        if self.phase == "RETURN_APPROACH"
        else self.standing_pitch(),
    ]
    s.loco.last_action = ((s.executed[:14] - s.loco.default) / s.loco.scale).astype(
        np.float32
    )
    legs = self.torso_command(type(s.loco).act(s.loco, s.scratch))
    arms = self.solve_arms(goals)
    if getattr(self, "idle_tuck_start", None) is not None and self.candidate.get(
        "idle_tuck_joint_q"
    ):
        idle_slice = slice((1 - self.side_index) * 7, (2 - self.side_index) * 7)
        if not hasattr(self, "idle_tuck_joint_from"):
            self.idle_tuck_joint_from = s.scratch.qpos[
                s.mapping.qpos[14:][idle_slice]
            ].copy()
            self.idle_tuck_start = float(s.data.time)
        idle_side = "right" if self.side == "left" else "left"
        target = np.array({}.get(idle_side, self.candidate["idle_tuck_joint_q"]))
        fraction = geometry.smoothstep(
            (float(s.data.time) - self.idle_tuck_start) / 6.0
        )
        q = self.idle_tuck_joint_from + fraction * (target - self.idle_tuck_joint_from)
        self.ik_q[idle_slice] = q
        self.command_q[idle_slice] = q
        arms[idle_slice] = (
            q
            + s.bias_scale
            * s.scratch.qfrc_bias[s.mapping.dofs[14:][idle_slice]]
            / s.native.kp[14:][idle_slice]
        )
    s.executed = np.r_[legs, arms]
    s.native.q_des = s.executed.copy()
    s.policy.q_des = s.executed.copy()


def walk(self, target):
    body = self.body_frame()
    error = target - body[:2, 3]
    now = float(self.s.data.time)
    heading_error = geometry.wrap_angle(
        self.target_yaw - np.arctan2(body[1, 0], body[0, 0])
    )
    twist = np.zeros(3)
    if self.phase in {"RETURN", "RETURN_APPROACH"}:
        world = np.array(
            [
                np.sign(error[0]) * max(0.15, min(0.25, 1.6 * abs(error[0])))
                if abs(error[0]) > 0.025
                else 0.0,
                np.sign(error[1]) * (0.15 if abs(error[1]) < 0.12 else 0.2)
                if abs(error[1]) > 0.025
                else 0.0,
            ]
        )
        heading_error = geometry.wrap_angle(
            self.target_yaw - np.arctan2(body[1, 0], body[0, 0])
        )
        next_index = [i for i in self.pick_order if i not in self.completed][0]
        cap = self.candidate.get("return_yaw_cap", 0.4)
        twist = np.r_[
            body[:2, :2].T @ world,
            np.clip(
                self.candidate.get("return_yaw_gain", 2.0) * heading_error, -cap, cap
            ),
        ] * geometry.smoothstep((now - self.phase_start) / 1.2)
        if self.walk_brake_start is None and np.linalg.norm(error) < 0.04:
            self.walk_brake_start = now
            self.walk_brake_command = twist.copy()
            self.stable_since = None
        reached = False
        if self.walk_brake_start is not None:
            age = now - self.walk_brake_start
            twist = self.walk_brake_command * (1 - geometry.smoothstep(age / 0.6))
            reached = (
                age > 1.2
                and np.linalg.norm(error) < 0.065
                and (np.linalg.norm(self.s.scratch.qvel[:2]) < 0.06)
            )
            if age > 3.0 and np.linalg.norm(error) > 0.065:
                self.walk_brake_start = None
                self.walk_brake_command = None
    else:
        velocity = body[:2, :2].T @ error
        distance = np.linalg.norm(error)
        if distance > 0.035:
            if self.completed and self.index in self.candidate.get(
                "world_walk_cans", []
            ):
                world = error / distance * max(0.15, min(0.18, 1.2 * distance))
                twist[:2] = body[:2, :2].T @ world
            else:
                twist[:2] = np.where(
                    np.abs(velocity) > 0.025,
                    np.sign(velocity)
                    * np.maximum(0.15, np.minimum(0.18, 1.2 * np.abs(velocity))),
                    0.0,
                )
        twist[2] = np.clip(1.2 * heading_error, -0.15, 0.15)
        if self.completed:
            delay = self.candidate.get("loaded_start_wait_s", 0.0)
            if now - self.phase_start < delay:
                twist[:] = 0.0
            elif 0 > 0:
                twist *= geometry.smoothstep(
                    (now - self.phase_start - delay)
                    / self.candidate["loaded_start_ramp_s"]
                )
        reached = (
            np.linalg.norm(error) < 0.045
            and np.linalg.norm(self.s.scratch.qvel[:2]) < 0.05
        )
        if self.index in self.candidate.get("smooth_arrival_cans", []):
            if getattr(self, "loaded_arrival_since", None) is None and distance < 0.065:
                self.loaded_arrival_since = now
                self.loaded_arrival_command = twist.copy()
            if getattr(self, "loaded_arrival_since", None) is not None:
                brake_age = now - self.loaded_arrival_since
                twist = self.loaded_arrival_command * (
                    1.0 - geometry.smoothstep(brake_age / 0.8)
                )
                reached = (
                    brake_age > 0.9
                    and distance < 0.045
                    and (np.linalg.norm(self.s.scratch.qvel[:2]) < 0.05)
                )
                if brake_age > 2.5 and distance > 0.045:
                    self.loaded_arrival_since = None
    self.stable_since = (
        (now if self.stable_since is None else self.stable_since) if reached else None
    )
    return (twist, self.stable_since is not None and now - self.stable_since > 0.7)
