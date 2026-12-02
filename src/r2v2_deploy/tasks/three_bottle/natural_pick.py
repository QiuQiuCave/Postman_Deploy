"""Single-hand Cartesian pickup through the shared Loco/PD control bus."""

import hashlib
import shutil
from dataclasses import asdict
import json
from pathlib import Path
import time
import mujoco
import numpy as np
from . import geometry
from ..contact_reach import safety_conditions
from ..physical_validity import effective_hand_control
from .forehand_phases import PICK_PHASES
from . import forehand_recording


class NaturalPick:
    limit_active_ik_seed = False

    def __init__(self, world, candidate, output):
        self.s = world
        self.candidate = candidate
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        source = Path(__file__)
        shutil.copyfile(source, self.output / "controller_source.py")
        self.source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
        self.side = candidate["side"]
        self.side_index = 0 if self.side == "left" else 1
        self.index = int(candidate["bottle_index"])
        self.s.active_bottle = self.index
        self.s.cargo_body = self.s.bottle_bodies[self.index]
        self.s.cargo_geom = self.s.bottle_geoms[self.index]
        self.s.proxy.object_body = self.s.cargo_body
        self.s.proxy.object_geom = self.s.cargo_geom
        self.s.proxy.side = self.side
        self.start_time = float(self.s.data.time)
        self.initial_base = self.body_frame()
        self.base_target = (
            self.initial_base[:2, 3] + candidate["advance"] * self.initial_base[:2, 0]
        )
        self.target_yaw = float(
            np.arctan2(self.initial_base[1, 0], self.initial_base[0, 0])
        )
        self.park = np.array(
            [np.linalg.inv(self.initial_base) @ x for x in self.s.held_goals()]
        )
        self.s.sync()
        self.plan_grasp()
        self.ik = mujoco.MjData(self.s.model)
        self.ik_q = self.s.data.qpos[self.s.mapping.qpos[14:]].copy()
        self.command_q = self.s.executed[14:].copy()
        self.failure = None
        self.success = False
        self.acquired = False
        self.loss_since = None
        self.held_since = None
        self.stable_since = None
        self.rows = []
        self.states = []
        self.events = []
        self.last_errors = []
        self.commands = [0, 0]
        self.enter("BASE_APPROACH")

    def body_frame(self):
        s = self.s
        R = s.scratch.xmat[s.base].reshape(3, 3)
        yaw = np.arctan2(R[1, 0], R[0, 0])
        T = np.eye(4)
        T[:3, :3] = geometry.rotation_z(yaw)
        T[:3, 3] = s.scratch.xpos[s.base]
        return T

    def pick_height(self):
        return {}.get(self.side, self.candidate.get("later_pick_height", 0.82))

    def standing_pitch(self):
        if self.phase in {
            "PREPARE_ABOVE",
            "TILT_DOWN",
            "DESCEND",
            "CLOSE",
            "PROBE",
            "EXTRACT",
            "GRASP_SETTLE",
            "UPRIGHT",
            "CARRY_RETRACT",
        }:
            return {}.get(str(self.index), 0.0)
        return 0.0

    def standing_torso_reference(self):
        return {}.get(str(self.index), None)

    def object_frame(self):
        T = np.eye(4)
        T[:3, :3] = self.s.scratch.xmat[self.s.cargo_body].reshape(3, 3)
        T[:3, 3] = self.s.scratch.xpos[self.s.cargo_body]
        return T

    def plan_grasp(self):
        """Plan a wrist pose; optional world frame avoids arbitrary can axial yaw."""
        obj = self.object_frame()
        key = str(self.index)
        relation = self.candidate.get("can_relations", {}).get(
            key, self.candidate["object_to_wrist"]
        )
        self.grasp = obj @ np.array(relation)
        self.grasp[:3, 3] += {}.get(
            key, self.candidate.get("world_offset", [0.0, 0.0, 0.004])
        )
        world = self.candidate.get("world_grasp_by_can", {}).get(key)
        if world is not None:
            self.grasp[:3, :3] = np.array(world["rotation"])
            self.grasp[:3, 3] = obj[:3, 3] + np.array(world["can_to_wrist"])
        self.grasp_q = np.array(
            self.candidate.get("can_seeds", {}).get(key, self.candidate["arm_qpos"])
        )
        self.pregrasp_can_position = obj[:3, 3].copy()

    def enter(self, phase):
        self.phase = phase
        self.phase_start = float(self.s.data.time)
        self.from_goal = self.s.held_goals()[self.side_index].copy()
        if phase == "PREPARE_ABOVE":
            self.ik_q[self.side_index * 7 : (self.side_index + 1) * 7] = self.grasp_q
        self.events.append({"time_s": self.phase_start, "phase": phase})
        print(f"{self.phase_start:.3f} {phase}", flush=True)

    def solve_arms(self, goals):
        s = self.s
        self.ik.qpos[:] = s.scratch.qpos
        self.ik.qvel[:] = s.scratch.qvel
        out = self.ik_q.copy()
        errors = []
        for side_i, side in enumerate(["left", "right"]):
            select = slice(side_i * 7, (side_i + 1) * 7)
            pos = s.mapping.qpos[14:][select]
            dofs = s.mapping.dofs[14:][select]
            ids = s.mapping.joints[14:][select]
            low = s.model.jnt_range[ids, 0] + 0.025
            high = s.model.jnt_range[ids, 1] - 0.025
            active_task = side == self.side and self.phase not in {
                "BASE_APPROACH",
                "TURN_TO_STATION",
                "EMPTY_READY",
            }
            shoulder_minimum = self.candidate.get('active_shoulder_roll_min_by_can', {}).get(str(self.index))
            minimum_phases=self.candidate.get('active_shoulder_roll_min_phases_by_can',{}).get(str(self.index))
            if minimum_phases is not None and self.phase not in minimum_phases:
                shoulder_minimum=None
            if active_task and shoulder_minimum is not None:
                if side != 'left':
                    raise ValueError('Shoulder minimum is a left-arm planning constraint')
                low[1] = max(low[1], shoulder_minimum)
            prior = self.grasp_q if active_task else s.scratch.qpos[pos]
            q = prior.copy() if active_task else out[select].copy()
            if active_task and self.limit_active_ik_seed:
                q = np.clip(q, low, high)
            wrist = s.model.body(side + "_hand_roll_link").id
            position_goal = goals[side_i, :3, 3].copy()
            feedback_phases = {}.get(
                side,
                self.candidate.get(
                    "wrist_feedback_phases",
                    [
                        "DESCEND",
                        "CLOSE",
                        "PROBE",
                        "EXTRACT",
                        "UPRIGHT",
                        "CLEAR_BEFORE_UPRIGHT",
                        "CARRY_RETRACT",
                        "WALK_TO_SHELF",
                        "SHELF_ALIGN",
                        "SHELF_LOWER",
                    ],
                ),
            )
            if (
                active_task
                and getattr(self, "completed", [])
                and (float(s.data.time) - self.phase_start > 1e-08)
                and (self.phase in feedback_phases)
            ):
                correction = self.candidate.get("later_wrist_feedback_gain", 0.0) * (
                    position_goal - s.scratch.xpos[wrist]
                )
                norm = np.linalg.norm(correction)
                if norm > self.candidate.get("wrist_feedback_cap_m", 0.015):
                    correction *= (
                        self.candidate.get("wrist_feedback_cap_m", 0.015) / norm
                    )
                position_goal += correction
            tq = np.empty(4)
            mujoco.mju_mat2Quat(tq, goals[side_i, :3, :3].ravel())
            jp = np.zeros((3, s.model.nv))
            jr = jp.copy()
            for _ in range(85):
                self.ik.qpos[pos] = q
                mujoco.mj_kinematics(s.model, self.ik)
                mujoco.mj_comPos(s.model, self.ik)
                ep = position_goal - self.ik.xpos[wrist]
                er = geometry.rotation_error(tq, self.ik.xquat[wrist])
                if np.linalg.norm(ep) < 0.0004 and np.linalg.norm(er) < 0.003:
                    break
                mujoco.mj_jacBody(s.model, self.ik, jp, jr, wrist)
                J = np.vstack([jp[:, dofs], 0.2 * jr[:, dofs]])
                q += geometry.bounded_step(
                    J,
                    np.r_[ep, 0.2 * er],
                    0.003,
                    prior - q,
                    np.maximum(low - q, -0.08),
                    np.minimum(high - q, 0.08),
                )
                q = np.clip(q, low, high)
            out[select] = q
            errors.append(
                [float(np.linalg.norm(ep)), float(np.degrees(np.linalg.norm(er)))]
            )
        self.ik_q = out
        self.command_q += np.clip(out - self.command_q, -0.014, 0.014)
        command = (
            self.command_q
            + self.s.bias_scale
            * s.scratch.qfrc_bias[s.mapping.dofs[14:]]
            / s.native.kp[14:]
        )
        self.last_errors = errors
        return np.clip(
            command,
            s.model.jnt_range[s.mapping.joints[14:], 0] + 0.02,
            s.model.jnt_range[s.mapping.joints[14:], 1] - 0.02,
        )

    def decision(self):
        s = self.s
        now = float(s.data.time)
        elapsed = now - self.phase_start
        body = self.body_frame()
        goals = np.array([body @ T for T in self.park])
        twist = np.zeros(3)
        if self.phase == "BASE_APPROACH":
            error = self.base_target - body[:2, 3]
            velocity = body[:2, :2].T @ error
            twist[:2] = np.clip(1.5 * velocity, -0.18, 0.18)
            distance = (
                np.linalg.norm(error)
                if getattr(self, "completed", [])
                else np.abs(error).max()
            )
            twist[:2] = np.where(
                distance > 0.035,
                np.where(
                    np.abs(velocity) > 0.015,
                    np.sign(velocity) * np.maximum(np.abs(twist[:2]), 0.15),
                    0.0,
                ),
                0.0,
            )
            twist[2] = np.clip(
                geometry.wrap_angle(
                    self.target_yaw - np.arctan2(body[1, 0], body[0, 0])
                ),
                -0.12,
                0.12,
            )
            good = (
                np.linalg.norm(error) < 0.04
                and np.linalg.norm(s.scratch.qvel[:2]) < 0.05
            )
            self.stable_since = (
                (now if self.stable_since is None else self.stable_since)
                if good
                else None
            )
            if self.stable_since is not None and now - self.stable_since > 0.6:
                self.enter("PREPARE_ABOVE")
            elif elapsed > 16:
                self.failure = "Standing approach did not settle"
        else:
            if self.phase == "PREPARE_ABOVE":
                target = self.grasp.copy()
                target[2, 3] += 0.16
                target[:3, :3] = self.from_goal[:3, :3]
                duration = 5.0
            elif self.phase == "TILT_DOWN":
                target = self.grasp.copy()
                target[2, 3] += self.candidate.get("pregrasp_height", 0.04)
                duration = 5.0
            elif self.phase == "DESCEND":
                target = self.grasp.copy()
                duration = 5.0
            elif self.phase == "CLOSE":
                target = self.grasp.copy()
                duration = self.candidate.get("close_duration_by_can", {}).get(
                    str(self.index), 4.0 if getattr(self, "completed", []) else 4.0
                )
                self.commands[self.side_index] = 1
            elif self.phase == "PROBE":
                target = self.grasp.copy()
                target[2, 3] += 0.035
                duration = 3.0
            elif self.phase == "EXTRACT":
                target = self.grasp.copy()
                target[2, 3] += 0.23
                duration = 5.0 if getattr(self, "completed", []) else 5.0
            else:
                target = self.from_goal.copy()
                duration = 2.0
            duration = (
                self.candidate.get("phase_durations_by_can", {})
                .get(str(self.index), {})
                .get(self.phase, duration)
            )
            goals[self.side_index] = geometry.mix_transform(
                self.from_goal, target, geometry.smoothstep(elapsed / duration)
            )
            if hasattr(self, "lift_goal_override"):
                override = self.lift_goal_override(elapsed, duration)
                if override is not None:
                    goals[self.side_index] = target = override
            if elapsed >= duration:
                actual = s.held_goals()[self.side_index]
                ep = np.linalg.norm(actual[:3, 3] - target[:3, 3])
                q0 = np.empty(4)
                q1 = q0.copy()
                mujoco.mju_mat2Quat(q0, target[:3, :3].ravel())
                mujoco.mju_mat2Quat(q1, actual[:3, :3].ravel())
                er = np.degrees(np.linalg.norm(geometry.rotation_error(q0, q1)))
                path_reached = ep < 0.006 and er < 8
                if self.phase in {"DESCEND", "CLOSE", "PROBE", "EXTRACT"}:
                    later = bool(getattr(self, "completed", []))
                    tolerance = {}.get(
                        self.phase,
                        self.candidate.get(
                            "contact_pose_tolerance_m", 0.015 if later else 0.006
                        ),
                    )
                    if (
                        later
                        and self.candidate.get("later_contact_pose_tolerance_m")
                        is not None
                    ):
                        tolerance = self.candidate["later_contact_pose_tolerance_m"]
                    path_reached = ep < tolerance and er < self.candidate.get(
                        "contact_angle_tolerance_deg", 10 if later else 8
                    )
                if self.phase == "TILT_DOWN":
                    limits = {}.get(self.side, {})
                    path_reached = ep < limits.get(
                        "position_m", 0.04
                    ) and er < limits.get("angle_deg", 20.0)
                alignment_required = False
                if (
                    self.phase in {"PREPARE_ABOVE", "TILT_DOWN"}
                    and alignment_required
                    and hasattr(self, "later_stance_yaw")
                ):
                    yaw = np.arctan2(body[1, 0], body[0, 0])
                    orientation_ready = abs(
                        geometry.wrap_angle(self.later_stance_yaw - yaw)
                    ) < np.deg2rad(5.0)
                    if self.standing_torso_reference():
                        target_torso = np.empty(4)
                        torso = s.model.jnt_bodyid[s.mapping.joints[13]]
                        mujoco.mju_mat2Quat(
                            target_torso,
                            np.array(self.standing_torso_reference()).ravel(),
                        )
                        orientation_ready = np.linalg.norm(
                            geometry.rotation_error(
                                target_torso, s.scratch.xquat[torso]
                            )
                        ) < np.deg2rad(5.0)
                    path_reached = (
                        path_reached
                        and orientation_ready
                        and (
                            np.linalg.norm(body[:2, 3] - self.later_stance_target)
                            < 0.025
                        )
                    )
                if path_reached:
                    if self.phase == "PREPARE_ABOVE":
                        self.enter("TILT_DOWN")
                    elif self.phase == "TILT_DOWN":
                        self.enter("DESCEND")
                    elif self.phase == "DESCEND":
                        self.enter("CLOSE")
                    elif self.phase == "CLOSE":
                        self.enter("PROBE")
                    elif self.phase == "PROBE":
                        if self.acquired:
                            self.enter("EXTRACT")
                        elif elapsed > duration + 1.0:
                            self.failure = (
                                "Probe did not establish real independent hand control"
                            )
                    elif self.phase == "EXTRACT" and self.acquired:
                        self.success = True
                elif elapsed > duration + 5:
                    self.failure = (
                        f"{self.phase} tracking error {ep * 1000:.1f}mm/{er:.1f}deg"
                    )
        hold_later = False
        if (getattr(self, "completed", []) and hold_later) and hasattr(self, "send"):
            self.send(goals, twist)
            return
        if hasattr(self, 'base_hold_command'):
            twist = self.base_hold_command(twist)
        s.loco.command[:] = twist
        s.loco.pose_command[:] = [
            self.pick_height() if getattr(self, "completed", []) else 0.82,
            self.standing_pitch(),
        ]
        s.loco.last_action = ((s.executed[:14] - s.loco.default) / s.loco.scale).astype(
            np.float32
        )
        legs = type(s.loco).act(s.loco, s.scratch)
        if hasattr(self, "torso_command"):
            legs = self.torso_command(legs)
        arms = self.solve_arms(goals)
        s.executed = np.r_[legs, arms]
        s.native.q_des = s.executed.copy()
        s.policy.q_des = s.executed.copy()

    def control_valid(self, row, airborne_hold):
        return airborne_hold

    check = forehand_recording.check
    run = forehand_recording.run
