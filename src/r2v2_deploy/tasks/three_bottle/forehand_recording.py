"""Physical checks,50Hz records,and immutable trial evidence."""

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


def check(self):
    s = self.s
    now = float(s.data.time)
    (left, right) = s.dual_measure()
    row = left if self.side == "left" else right
    hold = bool(effective_hand_control(row, 0.981))
    self.held_since = (
        (now if self.held_since is None else self.held_since) if hold else None
    )
    if self.held_since is not None and now - self.held_since >= 0.1:
        self.acquired = True
    valid_control = self.control_valid(row, hold)
    self.loss_since = (
        (now if self.loss_since is None else self.loss_since)
        if self.acquired and (not valid_control)
        else None
    )
    for name, bad in safety_conditions(
        row, 0.0 if self.loss_since is None else now - self.loss_since
    ):
        if bool(bad):
            self.failure = name
            break
    force = 0.0
    penetration = 0.0
    for k, c in enumerate(s.scratch.contact):
        (a, b) = (int(c.geom1), int(c.geom2))
        idle = set(s.bottle_geoms) - {s.cargo_geom}
        if c.dist < 0 and (a in idle and b in s.robot or (b in idle and a in s.robot)):
            f = np.empty(6)
            mujoco.mj_contactForce(s.model, s.scratch, k, f)
            force += np.linalg.norm(f[:3])
            penetration = max(penetration, -float(c.dist))
    if force > 150 or penetration > 0.003:
        self.failure = "Non-target can contact exceeded original 3mm/150N limits"
    if not hasattr(self, "inventory_bad_since"):
        self.inventory_bad_since = {}
    for bottle in s.all_bottles():
        index = bottle["id"] - 1
        if index == self.index:
            continue
        bad = (
            bottle["tilt_deg"] > 15
            if index not in getattr(self, "completed", [])
            else bottle["tilt_deg"] > 8 or bottle["upward_N"]["shelf"] < 0.8 * 0.981
        )
        since = self.inventory_bad_since.get(index)
        self.inventory_bad_since[index] = (
            (now if since is None else since) if bad else None
        )
        if (
            self.inventory_bad_since[index] is not None
            and now - self.inventory_bad_since[index] > 0.2
        ):
            self.failure = f"Non-active can {index} lost upright support"
    if s.steps % 100 == 0:
        self.rows.append(
            {
                "time_s": now,
                "phase": self.phase,
                "bottle": self.index,
                "base_yaw_deg": float(
                    np.degrees(
                        np.arctan2(
                            s.scratch.xmat[s.base].reshape(3, 3)[1, 0],
                            s.scratch.xmat[s.base].reshape(3, 3)[0, 0],
                        )
                    )
                ),
                "loco_command": s.loco.command.tolist(),
                "hold": hold,
                "acquired": self.acquired,
                "hand_upward_N": row["hand_vertical_force_N"],
                "contacts": row["active_hand_object_contact_count"],
                "object_tilt_deg": row["object_tilt_deg"],
                "prop_penetration_m": row["robot_prop_penetration_m"],
                "hand_penetration_m": row["hand_object_penetration_m"],
                "prop_force_N": row["robot_prop_force_N"],
                "self_penetration_m": row["robot_self_penetration_m"],
                "non_target_force_N": float(force),
                "non_target_penetration_m": penetration,
                "shelf_upward_N": row["middle_shelf_upward_N"],
                "body_joint_violation_rad": row["body_joint_violation_rad"],
                "base": s.scratch.xpos[s.base].tolist(),
                "object": self.object_frame().tolist(),
                "IK_errors_m_deg": self.last_errors,
            }
        )
    return row


def run(self, duration=45.0):
    s = self.s
    started = time.monotonic()
    last_report = -1.0
    while (
        not (self.failure or self.success) and s.data.time - self.start_time < duration
    ):
        if s.steps % 20 == 0:
            s.sync()
            if self.phase == "RETURN" and len(getattr(self, "completed", [])) > getattr(
                self, "saved_checkpoint_count", 0
            ):
                from .forehand_checkpoints import save

                self.saved_checkpoint_count = len(self.completed)
                save(
                    self,
                    self.output
                    / (
                        "after_first_shelf"
                        if len(self.completed) == 1
                        else "after_second_shelf"
                    ),
                )
            if self.phase in {
                "PREPARE_ABOVE",
                "TILT_DOWN",
                "DESCEND",
                "CLOSE",
                "PROBE",
                "EXTRACT",
                "UPRIGHT",
                "CARRY_RETRACT",
                "WALK_TO_SHELF",
                "SHELF_ALIGN",
                "SHELF_LOWER",
                "OPEN",
                "WITHDRAW",
                "SETTLE",
            }:
                key = f"can_{self.index + 1}_{self.phase.lower()}"
                if not hasattr(self, "saved_pick_boundaries"):
                    self.saved_pick_boundaries = []
                if key not in self.saved_pick_boundaries:
                    from .forehand_checkpoints import save

                    self.saved_pick_boundaries.append(key)
                    save(self, self.output / key)
            self.decision()
            self.states.append(
                (
                    float(s.data.time),
                    s.data.qpos.copy(),
                    s.data.qvel.copy(),
                    self.phase,
                    s.executed.copy(),
                    self.commands.copy(),
                )
            )
        if s.steps % 10 == 0:
            for i, side in enumerate(["left", "right"]):
                s.hands.command(side, self.commands[i])
            s.hands.update()
        s.native.apply(s.data)
        s.hands.apply(s.data)
        mujoco.mj_step(s.model, s.data)
        s.steps += 1
        if s.steps % 10 == 0:
            s.sync()
            self.check()
        if s.data.time - self.start_time - last_report > 1.0:
            last_report = s.data.time - self.start_time
            (self.output / "status.json").write_text(
                json.dumps(
                    {
                        "time_s": float(s.data.time),
                        "elapsed_s": last_report,
                        "phase": self.phase,
                        "failure": self.failure,
                        "acquired": self.acquired,
                        "base_xy": self.body_frame()[:2, 3].tolist(),
                        "base_yaw_deg": float(
                            np.degrees(
                                np.arctan2(
                                    self.body_frame()[1, 0], self.body_frame()[0, 0]
                                )
                            )
                        ),
                        "target_yaw_deg": float(np.degrees(self.target_yaw)),
                        "loco_command": s.loco.command.tolist(),
                    }
                )
            )
    s.sync()
    row = self.check()
    if not (self.failure or self.success):
        self.failure = "Trial duration budget reached"
    report = {
        "controller_sha256": self.source_sha256,
        "success": self.success,
        "failure": self.failure,
        "phase": self.phase,
        "actual_acquisition": self.acquired,
        "elapsed_s": float(s.data.time) - self.start_time,
        "wall_s": time.monotonic() - started,
        "initialization": s.initialization_audit,
        "candidate": self.candidate,
        "events": self.events,
        "final": self.rows[-1] if self.rows else {},
        "scope": "Single-bottle extraction test from post-putdown; no shelf/full-flow certification",
        "physical_state_writes_after_initialization": 0,
        "handoffs": 0,
        "debug": {
            "ik_q": self.ik_q.tolist(),
            "command_q": self.command_q.tolist(),
            "qdes": s.executed.tolist(),
            "actual": s.data.qpos[s.mapping.qpos].tolist(),
            "qvel": s.data.qvel[s.mapping.dofs].tolist(),
            "bias": s.scratch.qfrc_bias[s.mapping.dofs].tolist(),
            "torque": s.data.qfrc_actuator[s.mapping.dofs].tolist(),
            "gravity_scale": s.bias_scale,
            "goal": self.grasp.tolist(),
        },
    }
    (self.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    (self.output / "metrics.json").write_text(
        json.dumps(self.rows, separators=(",", ":")) + "\n"
    )
    np.savez_compressed(
        self.output / "states.npz",
        time_s=np.array([x[0] for x in self.states]),
        qpos=np.array([x[1] for x in self.states]),
        qvel=np.array([x[2] for x in self.states]),
        phase=np.array([x[3] for x in self.states]),
        qdes=np.array([x[4] for x in self.states]),
        hand_commands=np.array([x[5] for x in self.states]),
    )
    state = np.empty(mujoco.mj_stateSize(s.model, mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(s.model, s.data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    np.savez_compressed(
        self.output / "terminal_state.npz",
        integration_state=state,
        qpos=s.data.qpos,
        qvel=s.data.qvel,
        ctrl=s.data.ctrl,
        time_s=s.data.time,
    )
    print(
        json.dumps(
            {
                k: report[k]
                for k in [
                    "success",
                    "failure",
                    "phase",
                    "actual_acquisition",
                    "elapsed_s",
                    "wall_s",
                ]
            }
        ),
        flush=True,
    )
    return report
