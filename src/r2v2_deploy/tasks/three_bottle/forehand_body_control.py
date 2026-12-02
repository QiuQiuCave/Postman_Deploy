"""Loco commands,waist posture,and arm PD command composition."""

import hashlib
import shutil
import json
from pathlib import Path
import mujoco
import numpy as np
from . import geometry
from .forehand_phases import PICK_PHASES
from .idle_right_trajectory import apply_idle_right_offset
from . import direct_empty_return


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
    if self.candidate.get('repeat_match_first_torso', False):
        return legs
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
    if hasattr(self,'base_hold_command'):
        twist=self.base_hold_command(twist)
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
    if hasattr(self,'standing_height'):
        height=self.standing_height(height)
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
        target = np.array(self.candidate.get("idle_tuck_joint_q_by_side", {}).get(idle_side, self.candidate["idle_tuck_joint_q"]))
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
    apply_idle_right_offset(self, arms)
    direct_empty_return.apply_arms(self, arms)
    direct_empty_return.apply_early_fold(self, arms)
    direct_empty_return.hold_continuing_idle(self, arms)
    s.executed = np.r_[legs, arms]
    s.native.q_des = s.executed.copy()
    s.policy.q_des = s.executed.copy()


def native_yaw_command(config, heading_error, angular_velocity, moving):
    """Map heading feedback to the calibrated native Loco yaw input.

    A nonzero neutral may be needed with an asymmetric arm posture. Keep
    the existing native input cap; this function never sets body state.
    """
    cap = float(config.get('cap', .15))
    gain = float(config.get('gain', 1.2))
    damping = float(config.get('damping', 0.))
    bias = float(config.get('bias', 0.)) if moving or config.get('stationary_bias', False) else 0.
    if not np.isfinite([cap, gain, damping, bias]).all() or not 0. <= cap <= .6 or damping < 0.:
        raise ValueError('Loaded yaw feedback exceeds finite native control bounds')
    command = gain*heading_error+bias
    if damping:
        command -= damping*angular_velocity
    return float(np.clip(command, -cap, cap))


def loaded_heading_command(self, config, heading_error, angular_velocity, moving):
    """Reuse the established standing-pick inverse map and parking hysteresis."""
    if not config.get('standing_pick_map', False):
        return native_yaw_command(config, heading_error, angular_velocity, moving)
    park = float(config.get('park_deg', 1.))
    unpark = float(config.get('unpark_deg', 2.5))
    if not 0. < park < unpark <= 10.:
        raise ValueError('Loaded heading parking must stay within10deg')
    if abs(heading_error) < np.deg2rad(park):
        self.loaded_heading_parked = True
    elif abs(heading_error) > np.deg2rad(unpark):
        self.loaded_heading_parked = False
    if getattr(self, 'loaded_heading_parked', False):
        return 0.
    rate = np.clip(2*heading_error-.3*angular_velocity, -.1, .1)
    return float(min(.4,4*rate) if rate>0 else max(-.8,-.48+4*rate))


def walk(self, target):
    persistent_yaw = None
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
        final_approach = bool(getattr(self, 'first_transport_approached', False))
        approach_settings = self.candidate.get('loaded_final_approach_by_can', {}).get(str(self.index), {}) if final_approach else {}
        deadband = float(approach_settings.get('deadband_m', .035))
        speed_floor = float(approach_settings.get('speed_floor_mps', .15))
        if not .015 <= deadband <= .035 or not .15 <= speed_floor <= .18:
            raise ValueError('Final approach settings outside established local command bounds')
        if distance > deadband:
            if self.index in self.candidate.get(
                "world_walk_cans", []
            ):
                world = error / distance * max(0.15, min(0.18, 1.2 * distance))
                twist[:2] = body[:2, :2].T @ world
            else:
                twist[:2] = np.where(
                    np.abs(velocity) > min(.025, deadband),
                    np.sign(velocity)
                    * np.maximum(speed_floor, np.minimum(0.18, 1.2 * np.abs(velocity))),
                    0.0,
                )
        yaw_gain = self.candidate.get('first_loaded_yaw_gain', 1.2) if not self.completed else 1.2
        twist[2] = np.clip(yaw_gain * heading_error, -0.15, 0.15)
        yaw_control = self.candidate.get('loaded_yaw_control_by_can', {}).get(str(self.index))
        if yaw_control is not None:
            twist[2] = loaded_heading_command(self, yaw_control, heading_error,
                self.s.scratch.qvel[5], np.linalg.norm(twist[:2]) > .05)
            if yaw_control.get('keep_feedback_at_arrival', False):
                persistent_yaw = twist[2]
        if self.index in self.candidate.get('loaded_arrival_zero_yaw_cans', []):
            if distance < .045:
                self.loaded_yaw_arrival_parked = True
            elif distance > .08:
                self.loaded_yaw_arrival_parked = False
            if getattr(self, 'loaded_yaw_arrival_parked', False):
                twist[2] = 0.
        if self.index in self.candidate.get('loaded_arrival_park_xy_cans', []):
            park_radius = float(approach_settings.get('park_radius_m', .045))
            if not .02 <= park_radius <= .045:
                raise ValueError('XY park radius must stay within the original arrival zone')
            if distance < park_radius:
                self.loaded_xy_arrival_parked = True
            elif distance >= .045:
                # Resume correction outside the unchanged arrival circle.
                # A wider parking hysteresis can otherwise latch zero input
                # just outside acceptance and prevent any further approach.
                self.loaded_xy_arrival_parked = False
            if getattr(self, 'loaded_xy_arrival_parked', False):
                # Stop issuing the minimum walking speed inside the existing
                # arrival zone, so the unchanged velocity/stability gate can pass.
                twist[:2] = 0.
        if (self.index in self.candidate.get('loaded_final_approach_zero_yaw_cans', [])
                and getattr(self, 'first_transport_approached', False)):
            twist[2] = 0.
        if not self.completed and self.candidate.get("first_loaded_start_ramp_s", 0) > 0:
            twist *= geometry.smoothstep(
                (now - self.phase_start) / self.candidate["first_loaded_start_ramp_s"]
            )
        if self.completed:
            delay = self.candidate.get("loaded_start_wait_s", 0.0)
            if now - self.phase_start < delay:
                twist[:] = 0.0
            elif self.candidate.get('loaded_start_ramp_s_by_can', {}).get(str(self.index), 0.) > 0:
                twist *= geometry.smoothstep(
                    (now - self.phase_start - delay)
                    / self.candidate['loaded_start_ramp_s_by_can'][str(self.index)]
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
    arrival_zero = (self.index in self.candidate.get('loaded_final_zero_priority_cans', [])
        and (getattr(self, 'loaded_yaw_arrival_parked', False)
             or getattr(self, 'first_transport_approached', False)))
    if persistent_yaw is not None and not arrival_zero:
        # Brake horizontal walking without switching off the heading servo.
        # Ramping a calibrated raw neutral through zero can command the wrong
        # physical turn, so only XY follows the legacy arrival/start ramps.
        twist[2] = persistent_yaw
    self.stable_since = (
        (now if self.stable_since is None else self.stable_since) if reached else None
    )
    return (twist, self.stable_since is not None and now - self.stable_since > 0.7)
