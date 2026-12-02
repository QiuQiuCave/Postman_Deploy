"""Single-hand pick/carry/place sequence in the isolated forehand experiment."""

import hashlib
import shutil
import json
from pathlib import Path
import mujoco
import numpy as np
from . import geometry
from .natural_pick import NaturalPick
from .forehand_phases import PICK_PHASES
from . import forehand_grasp_control
from . import forehand_body_control


class NaturalDelivery(NaturalPick):
    def close_reference(self):
        by_can = self.candidate.get("close_can_in_hand_by_can", {})
        if str(self.index) in by_can:
            return by_can[str(self.index)]
        return (
            self.candidate.get("later_close_can_in_hand", None)
            if self.completed
            else None
        )

    def __init__(self, world, candidate, output):
        self.completed = []
        self.support_since = None
        self.release_done = False
        self.carry_frame = None
        self.phase_target = None
        self.milestones = []
        self.upright_reference_refresh_count = 0
        self.transport_reference_refresh_count = 0
        super().__init__(world, candidate, output)
        self.original_open_poses = {
            side: hand.poses[0].copy()
            for (side, hand) in world.hands.controllers.items()
        }
        shutil.copyfile(__file__, self.output / "workflow_source.py")
        self.workflow_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        self.first_bottle_position = self.object_frame()[:3, 3].copy()
        self.pick_base = self.base_target.copy()
        self.first_stance_yaw = self.target_yaw
        self.waist_command = float(self.s.data.qpos[self.s.mapping.qpos[12]])
        self.upright_yaw = self.target_yaw
        self.three_bottles = bool(candidate.get("three_bottles", False))
        self.pick_order = candidate.get("pick_order", [0, 2, 1])

    def bottom(self):
        obj = self.object_frame()
        z = obj[2, 2]
        return float(obj[2, 3] - 0.06 * abs(z) - 0.02 * np.sqrt(max(0.0, 1 - z * z)))

    def rim(self):
        s = self.s
        return max(
            (
                float(
                    s.scratch.geom_xpos[s.model.geom(name).id, 2]
                    + s.model.geom_size[s.model.geom(name).id, 2]
                )
                for name in [
                    "crate_front_wall",
                    "crate_back_wall",
                    "crate_left_wall",
                    "crate_right_wall",
                ]
            )
        )

    def support_good(self, row, settled=False):
        s = self.s
        return bool(
            s.shelf_support(row)
            and row["middle_shelf_upward_N"] > 0.8 * 0.981
            and (row["object_tilt_deg"] < 8)
            and (
                not settled
                or (
                    row["object_linear_speed_mps"] < 0.02
                    and row["object_angular_speed_radps"] < 0.15
                )
            )
        )

    def control_valid(self, row, airborne_hold):
        support = self.phase in {
            "SHELF_LOWER",
            "OPEN",
            "WITHDRAW",
            "SETTLE",
            "RETURN",
        } and self.s.shelf_support(row)
        return airborne_hold or support or self.release_done

    def enter(self, phase):
        if phase == "PROBE" and self.close_reference():
            self.grasp = self.seated_close_goal.copy()
        if phase == "DESCEND" and self.completed:
            position = self.object_frame()[:3, 3].copy()
            self.grasp[:3, 3] += position - self.pregrasp_can_position
            if hasattr(self, "reference_shift"):
                self.reference_shift += position - self.pregrasp_can_position
            self.pregrasp_can_position = position
        super().enter(phase)
        if phase == "CLOSE" and self.close_reference():
            self.seated_close_goal = self.grasp.copy()
            self.seated_close_goal[:3, 3] = self.object_frame()[:3, 3] - self.grasp[
                :3, :3
            ] @ np.array(self.close_reference())
            self.seated_close_origin = self.seated_close_goal.copy()
        self.support_since = None
        if phase in {"RETURN", "RETURN_APPROACH"}:
            self.walk_brake_start = None
            self.walk_brake_command = None
        if phase == "PREPARE_ABOVE" and (not self.completed):
            self.pick_base = self.body_frame()[:2, 3].copy()
        if phase == "PREPARE_ABOVE" and self.completed:
            self.later_stance_target = self.body_frame()[:2, 3].copy()
            self.later_stance_target += [0.0, 0.0]
            stance_offset = {}.get(str(self.index), None)
            if stance_offset:
                self.later_stance_target = self.object_frame()[:2, 3] + stance_offset
            headings = self.candidate.get("pick_heading_degs", {})
            self.later_stance_yaw = np.deg2rad(
                headings.get(str(self.index), np.degrees(self.target_yaw))
            )
        if phase == "CLEAR_BEFORE_UPRIGHT":
            self.clear_from = self.from_goal.copy()
            self.clear_target = self.body_frame()[:2, 3].copy()
            self.clear_target += [0.025, -0.18]
            self.clear_wrist_target = self.clear_from.copy()
            self.clear_wrist_target[:2, 3] += [0.0, -0.08]
            self.stable_since = None
        if phase == "GRASP_SETTLE":
            self.phase_target = self.from_goal.copy()
        if phase == "UPRIGHT":
            obj = self.object_frame()
            self.object_to_hand = np.linalg.inv(obj) @ self.from_goal
            self.upright_yaw = float(np.arctan2(obj[1, 0], obj[0, 0]))
            self.upright_yaw += np.deg2rad(
                self.candidate.get("upright_axial_offset_by_can", {}).get(
                    str(self.index), 0.0
                )
            )
            target = obj.copy()
            target[:3, :3] = geometry.rotation_z(self.upright_yaw)
            if self.completed:
                target[:3, 3] -= 0.0 * self.body_frame()[:3, 0]
            self.object_from = self.object_frame().copy()
            self.object_goal = target.copy()
            self.phase_target = target @ self.object_to_hand
        elif phase == "CARRY_RETRACT":
            if self.completed and self.candidate.get("later_idle_hand_body_xyz"):
                idle_index = 1 - self.side_index
                self.idle_tuck_from = self.park[idle_index].copy()
                self.idle_tuck_target = self.idle_tuck_from.copy()
                idle_side = "right" if self.side == "left" else "left"
                self.idle_tuck_target[:3, 3] = {}.get(
                    idle_side, self.candidate["later_idle_hand_body_xyz"]
                )
                self.idle_tuck_start = None
            body = self.body_frame()
            target = np.eye(4)
            target[:3, :3] = geometry.rotation_z(self.upright_yaw)
            target[:3, 3] = body[:3, 3] + body[:3, :3] @ np.array(
                [0.37, 0.14 if self.side == "left" else -0.14, 0.0]
            )
            target[2, 3] = {}.get(self.side, 1.18)
            self.object_from = self.object_frame().copy()
            self.object_goal = target.copy()
            self.phase_target = target @ self.object_to_hand
        elif phase == "WALK_TO_SHELF":
            self.wrist_carry_frame = np.linalg.inv(self.body_frame()) @ self.from_goal
            self.carry_frame = np.linalg.inv(self.body_frame()) @ self.object_frame()
            self.shelf_x = self.candidate.get("shelf_x_by_can", {}).get(
                str(self.index), -0.6 - 0.28 * len(self.completed)
            )
            gid = self.s.model.geom("rack_level_1").id
            shelf_y = (
                self.candidate.get("later_shelf_y", 2.17) if self.completed else 2.17
            )
            point = np.array([self.shelf_x, shelf_y, self.s.scratch.geom_xpos[gid, 2]])
            local = self.s.scratch.geom_xmat[gid].reshape(3, 3).T @ (
                point - self.s.scratch.geom_xpos[gid]
            )
            if np.any(np.abs(local[:2]) + 0.025 > self.s.model.geom_size[gid, :2]):
                self.failure = (
                    "Planned bottle center lies outside actual shelf support area"
                )
            self.walk_target = np.array(
                [self.shelf_x + (0.18 if self.side == "left" else -0.18), 1.66]
            )
            if self.completed:
                self.walk_target[1] = self.candidate.get(
                    "shelf_stand_y_by_can", {}
                ).get(str(self.index), self.candidate.get("later_shelf_stand_y", 1.66))
            self.loaded_arrival_since = None
            self.loaded_yaw_arrival_parked = False
            self.loaded_aisle_pending = False
            aisle_y = {}.get(self.side)
            if self.completed and aisle_y is not None:
                self.walk_target[1] = aisle_y
                self.loaded_aisle_pending = True
        elif phase == "SHELF_ALIGN":
            target = np.eye(4)
            target[:3, :3] = geometry.rotation_z(self.upright_yaw)
            target[:3, 3] = [self.shelf_x, 2.17, 1.17]
            if self.completed:
                target[1, 3] = self.candidate.get("later_shelf_y", 2.17)
            self.object_from = self.object_frame().copy()
            self.object_goal = target.copy()
            self.phase_target = target @ self.object_to_hand
        elif phase == "SHELF_LOWER":
            self.phase_target = self.from_goal.copy()
        elif phase == "OPEN":
            self.phase_target = self.from_goal.copy()
            self.commands[self.side_index] = 0
        elif phase == "WITHDRAW":
            self.plan_withdrawal()
            self.withdraw_pending = str(self.index) in self.candidate.get(
                "withdraw_palm_clear_by_can", {}
            )
        elif phase == "SETTLE":
            self.phase_target = self.from_goal.copy()
        elif phase == "RETURN":
            if getattr(self, "idle_tuck_start", None) is not None:
                idle_index = 1 - self.side_index
                self.park[idle_index] = (
                    np.linalg.inv(self.body_frame()) @ self.s.held_goals()[idle_index]
                )
            self.idle_tuck_start = None
            self.park[self.side_index] = (
                np.linalg.inv(self.body_frame()) @ self.from_goal
            )
            self.walk_target = self.pick_base.copy()
            next_index = [i for i in self.pick_order if i not in self.completed][0]
            delta = (
                self.s.scratch.xpos[self.s.bottle_bodies[next_index], :2]
                - self.first_bottle_position[:2]
            )
            self.walk_target += delta
            if (
                self.candidate.get("can_sides", {}).get(str(next_index), "left")
                == "right"
            ):
                self.walk_target[0] -= 2 * (
                    self.pick_base[0] - self.first_bottle_position[0]
                )
            self.return_pick_target = self.walk_target.copy()
            self.return_pick_target[1] = min(
                self.return_pick_target[1], self.candidate.get("return_stand_y", 1.93)
            )
            self.walk_target = np.array([self.return_pick_target[0], 1.45])
        elif phase == "RETURN_APPROACH":
            self.walk_target = self.return_pick_target.copy()

    def plan_withdrawal(self):
        self.phase_target = self.from_goal.copy()
        palm_clear = self.candidate.get("withdraw_palm_clear_by_can", {}).get(
            str(self.index)
        )
        if palm_clear is not None:
            clear_lift = float(self.candidate.get('withdraw_clear_lift_m_by_can', {}).get(str(self.index), .06))
            final_lift = float(self.candidate.get('withdraw_final_lift_m_by_can', {}).get(str(self.index), .02))
            if (not np.isfinite([clear_lift, final_lift]).all()
                    or not 0. <= clear_lift <= .06 or not 0. <= final_lift <= .02):
                raise ValueError('Empty-hand withdrawal lifts must stay inside original0–60/0–20mm bounds')
            self.withdraw_midpoint = self.from_goal.copy()
            self.withdraw_midpoint[:3, 3] += float(palm_clear) * self.from_goal[
                :3, 1
            ] + np.array([0, 0, clear_lift])
            self.phase_target = self.withdraw_midpoint.copy()
            self.phase_target[:3, 3] += -0.17 * self.initial_base[:3, 0] + np.array(
                [0, 0, final_lift]
            )
        else:
            self.phase_target[:3, 3] += -0.17 * self.initial_base[:3, 0] + np.array(
                [0, 0, 0.08]
            )

    object_feedback = forehand_grasp_control.object_feedback

    def pick_reference_path(self):
        return self.candidate.get("measured_pick_reference_by_can", {}).get(
            str(self.index), None
        )

    lift_goal_override = forehand_grasp_control.lift_goal_override
    torso_command = forehand_body_control.torso_command
    send = forehand_body_control.send
    walk = forehand_body_control.walk

    def advance_next_can(self, approach=False):
        s = self.s
        self.index = [i for i in self.pick_order if i not in self.completed][0]
        self.side = self.candidate.get("can_sides", {}).get(str(self.index), "left")
        self.side_index = 0 if self.side == "left" else 1
        s.proxy.side = self.side
        self.grasp_q = np.array(
            self.candidate.get("can_seeds", {}).get(
                str(self.index), self.candidate["arm_qpos"]
            )
        )
        s.active_bottle = self.index
        s.cargo_body = s.bottle_bodies[self.index]
        s.cargo_geom = s.bottle_geoms[self.index]
        s.proxy.object_body = s.cargo_body
        s.proxy.object_geom = s.cargo_geom
        self.plan_grasp()
        if self.pick_reference_path():
            with np.load(self.pick_reference_path()) as z:
                self.reference_shift = self.pregrasp_can_position - z["bottle_position"]
        self.acquired = False
        self.held_since = None
        self.loss_since = None
        self.release_done = False
        self.upright_reference_refresh_count = 0
        self.transport_reference_refresh_count = 0
        self.loaded_raise_start = None
        self.base_target = self.walk_target.copy()
        self.stable_since = None
        self.enter("BASE_APPROACH" if approach else "PREPARE_ABOVE")

    def decision(self):
        if (
            self.completed
            and self.candidate.get("inactive_open_thumb") is not None
            and (
                self.phase
                in {
                    "LOADED_CLEAR_TABLE",
                    "WALK_TO_SHELF",
                    "SHELF_ALIGN",
                    "SHELF_LOWER",
                    "OPEN",
                    "WITHDRAW",
                    "SETTLE",
                }
            )
        ):
            idle = self.s.hands.controllers["right" if self.side == "left" else "left"]
            pose = idle.poses[0].copy()
            pose[0] = self.candidate["inactive_open_thumb"]
            if np.any(pose < idle.lower) or np.any(pose > idle.upper):
                raise ValueError("Inactive hand rest pose outside finger limits")
            idle.poses[0] = pose
            if idle.command == 0:
                idle.input.target_position = pose.tolist()
        if (
            self.completed
            and self.phase
            in self.candidate.get("warm_start_phases_by_can", {}).get(
                str(self.index), self.candidate.get("later_warm_start_phases", [])
            )
        ) and self.phase not in PICK_PHASES | {"RETURN", "RETURN_APPROACH"}:
            self.grasp_q = self.ik_q[
                self.side_index * 7 : (self.side_index + 1) * 7
            ].copy()
        grip_pose = {}.get(str(self.index), {}.get(self.side, None))
        grip_phases = {}.get(
            str(self.index),
            {}.get(self.side, self.candidate.get("later_grip_phases", [self.phase])),
        )
        if self.completed and grip_pose and (self.phase in grip_phases):
            hand = self.s.hands.controllers[self.side]
            pose = np.array(grip_pose)
            if np.any(pose < hand.lower) or np.any(pose > hand.upper):
                raise ValueError("Grip pose outside original finger limits")
            hand.poses[1] = pose.copy()
            if hand.command == 1:
                hand.input.target_position = pose.tolist()
        if self.phase in PICK_PHASES:
            super().decision()
            if self.success:
                self.success = False
                if (
                    self.bottom() < self.rim() + 0.025
                    or self.held_since is None
                    or self.s.data.time - self.held_since < 0.2
                ):
                    self.failure = "Extraction endpoint lacks real sustained hold and 25mm rim clearance"
                    return
                self.milestones.append(
                    {
                        "time_s": float(self.s.data.time),
                        "bottle": self.index,
                        "event": "actual_single_hand_extraction",
                        "rim_clearance_m": self.bottom() - self.rim(),
                        "handoffs": 0,
                    }
                )
                if self.completed and 0.0 > 0:
                    self.enter("GRASP_SETTLE")
                else:
                    self.enter("UPRIGHT")
            return
        s = self.s
        now = float(s.data.time)
        if self.phase == "WITHDRAW" and getattr(self, "withdraw_pending", False):
            self.from_goal = s.held_goals()[self.side_index].copy()
            self.phase_start = now
            self.plan_withdrawal()
            self.withdraw_pending = False
        elapsed = now - self.phase_start
        body = self.body_frame()
        goals = np.array([body @ T for T in self.park])
        twist = np.zeros(3)
        target = self.phase_target
        (left, right) = s.dual_measure()
        row = left if self.side == "left" else right
        if self.phase == "GRASP_SETTLE":
            goals[self.side_index] = self.phase_target.copy()
            if elapsed >= 12.0:
                self.enter("UPRIGHT")
            self.send(goals, twist)
            return
        if self.phase == "CLEAR_BEFORE_UPRIGHT":
            goals[self.side_index] = geometry.mix_transform(
                self.clear_from,
                self.clear_wrist_target,
                geometry.smoothstep(elapsed / 3.0),
            )
            (twist, reached) = self.walk(self.clear_target)
            twist[2] = np.clip(
                6.0
                * geometry.wrap_angle(
                    self.later_stance_yaw - np.arctan2(body[1, 0], body[0, 0])
                ),
                -0.6,
                0.6,
            )
            raised = (
                self.loaded_raise_start is not None
                and now - self.loaded_raise_start > 2.0
            )
            if reached and raised and (elapsed > 3.0):
                self.later_stance_target = body[:2, 3].copy()
                self.enter("UPRIGHT")
            elif elapsed > 18.0:
                self.failure = "Held clearance retreat did not settle safely"
            self.send(goals, twist)
            return
        duration = {
            "UPRIGHT": 4.0,
            "CARRY_RETRACT": 5.0,
            "SHELF_ALIGN": 5.5,
            "OPEN": 2.5,
            "WITHDRAW": 4.0,
            "SETTLE": 2.0,
        }.get(self.phase, 1.0)
        duration = self.candidate.get("delivery_durations_by_can", {}).get(
            str(self.index), {}
        ).get(self.phase, duration)
        if self.completed and self.phase == "UPRIGHT":
            duration = 4.0
        palm_withdraw = self.phase == "WITHDRAW" and str(
            self.index
        ) in self.candidate.get("withdraw_palm_clear_by_can", {})
        if palm_withdraw:
            retract_duration = float(self.candidate.get(
                'empty_withdraw_retract_s_by_can', {}).get(str(self.index), 4.0))
            if not np.isfinite(retract_duration) or not 2.0 <= retract_duration <= 4.0:
                raise ValueError('Empty withdrawal retraction must remain within2–4s')
            # Keep the original first2s palm-separation path and all final
            # tracking/contact/support gates. Only the empty retraction is timed.
            duration = 2.0 + retract_duration
        if self.phase in {"WALK_TO_SHELF", "RETURN", "RETURN_APPROACH"}:
            if self.phase == "WALK_TO_SHELF":
                wanted = body @ self.carry_frame
                wanted[:3, :3] = geometry.rotation_z(self.upright_yaw)
                goals[self.side_index] = self.object_feedback(wanted)
            (twist, reached) = self.walk(self.walk_target)
            if (self.phase=='RETURN'
                    and len(self.completed) in self.candidate.get('continuous_empty_return_after_counts', [])
                    and np.linalg.norm(self.walk_target-body[:2,3]) < .065
                    and body[1,3]<1.60):
                # This is the aisle guide; the following stance phase retains
                # the final position, velocity, heading and arm-settling gates.
                reached=True
            if reached:
                if self.phase == "WALK_TO_SHELF" and getattr(
                    self, "loaded_aisle_pending", False
                ):
                    self.loaded_aisle_pending = False
                    self.walk_target[1] = self.candidate.get(
                        "shelf_stand_y_by_can", {}
                    ).get(
                        str(self.index), self.candidate.get("later_shelf_stand_y", 1.66)
                    )
                    self.stable_since = None
                elif self.phase == "WALK_TO_SHELF":
                    self.enter("SHELF_ALIGN")
                elif self.phase == "RETURN":
                    self.enter("RETURN_APPROACH")
                else:
                    self.advance_next_can()
            elif elapsed > 100.0:
                self.failure = (
                    "Loaded/empty locomotion did not settle at its standing target"
                )
        elif self.phase == "SHELF_LOWER":
            goals[self.side_index] = self.phase_target.copy()
            goals[self.side_index, 2, 3] -= min(0.11, 0.012 * elapsed)
            good = self.support_good(row, True)
            self.support_since = (
                (now if self.support_since is None else self.support_since)
                if good
                else None
            )
            if self.support_since is not None and now - self.support_since > 0.2:
                self.enter("OPEN")
            elif elapsed > 12.0:
                self.failure = (
                    "Shelf lowering did not establish measured stable shelf load"
                )
        else:
            goals[self.side_index] = geometry.mix_transform(
                self.from_goal, target, geometry.smoothstep(elapsed / duration)
            )
            if palm_withdraw:
                goals[self.side_index] = (
                    geometry.mix_transform(
                        self.from_goal,
                        self.withdraw_midpoint,
                        geometry.smoothstep(elapsed / 2.0),
                    )
                    if elapsed < 2.0
                    else geometry.mix_transform(
                        self.withdraw_midpoint,
                        target,
                        geometry.smoothstep((elapsed - 2.0) / retract_duration),
                    )
                )
            if self.phase in {"UPRIGHT", "CARRY_RETRACT", "SHELF_ALIGN"}:
                object_ref = geometry.mix_transform(
                    self.object_from,
                    self.object_goal,
                    geometry.smoothstep(elapsed / duration),
                )
                goals[self.side_index] = self.object_feedback(object_ref)
                target = goals[self.side_index]
            if self.phase == "OPEN" and elapsed > duration:
                if self.support_good(row, True):
                    self.release_done = True
                    self.enter("WITHDRAW")
                elif elapsed > duration + 3:
                    self.failure = "Bottle not independently supported after opening"
            elif self.phase == "SETTLE":
                clear = (
                    left["active_hand_object_contact_count"] == 0
                    and right["active_hand_object_contact_count"] == 0
                )
                good = self.support_good(row, True) and clear
                self.support_since = (
                    (now if self.support_since is None else self.support_since)
                    if good
                    else None
                )
                if self.support_since is not None and now - self.support_since > 1.0:
                    self.completed.append(self.index)
                    self.milestones.append(
                        {
                            "time_s": now,
                            "bottle": self.index,
                            "event": "shelf_placed_released_hands_clear",
                            "upward_N": row["middle_shelf_upward_N"],
                            "tilt_deg": row["object_tilt_deg"],
                            "handoffs": 0,
                        }
                    )
                    if not self.three_bottles or len(
                        self.completed
                    ) >= self.candidate.get("max_bottles", 3):
                        self.success = True
                    else:
                        self.enter("RETURN")
                elif elapsed > 5.0:
                    self.failure = "Released can did not settle with both hands clear"
            elif elapsed >= duration:
                actual = s.held_goals()[self.side_index]
                ep = np.linalg.norm(actual[:3, 3] - target[:3, 3])
                q0 = np.empty(4)
                q1 = np.empty(4)
                mujoco.mju_mat2Quat(q0, target[:3, :3].ravel())
                mujoco.mju_mat2Quat(q1, actual[:3, :3].ravel())
                er = np.degrees(np.linalg.norm(geometry.rotation_error(q0, q1)))
                object_good = self.phase not in {
                    "UPRIGHT",
                    "CARRY_RETRACT",
                    "SHELF_ALIGN",
                } or (
                    np.linalg.norm(self.object_frame()[:3, 3] - self.object_goal[:3, 3])
                    < 0.006
                    and row["object_tilt_deg"] < 6
                )
                if ep < 0.008 and er < 8 and object_good:
                    if self.phase == "UPRIGHT":
                        following = getattr(
                            self, "upright_follow_phase", "CARRY_RETRACT"
                        )
                        self.upright_follow_phase = "CARRY_RETRACT"
                        self.enter(following)
                    elif self.phase == "CARRY_RETRACT":
                        self.enter("WALK_TO_SHELF")
                    elif self.phase == "SHELF_ALIGN":
                        self.enter("SHELF_LOWER")
                    elif self.phase == "WITHDRAW":
                        self.enter("SETTLE")
                elif elapsed > duration + 5:
                    self.failure = (
                        f"{self.phase} tracking error {ep * 1000:.1f}mm/{er:.1f}deg"
                    )
        self.send(goals, twist)

    def run(self, duration=180.0):
        report = super().run(duration)
        report.update(
            workflow_sha256=self.workflow_sha256,
            scope=self.s.initialization_audit.get(
                "scope", "Single continuous post-putdown pick/transport/shelf run"
            ),
            completed_bottles=self.completed,
            milestones=self.milestones,
            handoffs=0,
            final_inventory=self.s.all_bottles(),
        )
        (self.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        return report
