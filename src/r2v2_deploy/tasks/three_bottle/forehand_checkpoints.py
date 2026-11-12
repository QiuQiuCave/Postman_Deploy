"""Initialization-only checkpoints for rapid continuation of local IK trials."""

import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from .forehand_state import unpack


def pack(value):
    if isinstance(value, np.ndarray):
        return {"_array": value.tolist(), "dtype": str(value.dtype)}
    if isinstance(value, np.generic):
        return pack(value.item())
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, Path):
        return {"_path": str(value)}
    if isinstance(value, tuple):
        return {"_tuple": [pack(x) for x in value]}
    if isinstance(value, list):
        return [pack(x) for x in value]
    if isinstance(value, dict) and all(isinstance(k, str) for k in value):
        return {k: pack(v) for k, v in value.items()}
    raise TypeError(type(value).__name__)


def numeric_state(obj, skip=()):
    attrs, omitted = {}, {}
    for name, value in vars(obj).items():
        if name in skip:
            continue
        try:
            attrs[name] = pack(value)
        except (TypeError, ValueError):
            omitted[name] = type(value).__name__
    return {"attrs": attrs, "omitted": omitted}


def save(controller, folder):
    """Save immediately before a 50 Hz decision, without stepping physics."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    s = controller.s
    state = np.empty(mujoco.mj_stateSize(s.model, mujoco.mjtState.mjSTATE_INTEGRATION))
    mujoco.mj_getState(s.model, s.data, state, mujoco.mjtState.mjSTATE_INTEGRATION)
    np.savez_compressed(
        folder / "checkpoint.npz", integration_state=state, executed=s.executed
    )
    hands = {}
    for side, hand in s.hands.controllers.items():
        hands[side] = {
            "input": {
                key: pack(getattr(hand.input, key))
                for key in [
                    "current_position",
                    "current_velocity",
                    "current_acceleration",
                    "target_position",
                    "target_velocity",
                    "target_acceleration",
                    "max_velocity",
                    "max_acceleration",
                    "max_jerk",
                ]
            },
            "reference": {
                key: pack(getattr(hand.reference, key))
                for key in ["position", "velocity", "acceleration"]
            },
            "attrs": {
                key: pack(getattr(hand, key))
                for key in ["command", "command_changes", "finished"]
            },
            "poses": {str(key): pack(value) for key, value in hand.poses.items()},
        }
    result = {
        "version": 1,
        "mujoco_version": mujoco.__version__,
        "time_s": float(s.data.time),
        "steps": s.steps,
        "boundary": "before_50Hz_decision",
        "checkpoint_sha256": hashlib.sha256(
            (folder / "checkpoint.npz").read_bytes()
        ).hexdigest(),
        "controller": numeric_state(
            controller,
            {
                "s",
                "output",
                "ik",
                "rows",
                "states",
                "candidate",
                "source_sha256",
                "workflow_sha256",
                "start_time",
            },
        ),
        "policies": {
            name: numeric_state(policy)
            for name, policy in [
                ("loco", s.loco),
                ("native", s.native),
                ("reach", s.policy),
            ]
        },
        "hands": hands,
    }
    (folder / "controller.json").write_text(
        json.dumps(result, separators=(",", ":")) + "\n"
    )
    return result


def restore(controller, folder):
    """Restore only while initializing a new trial, before its first mj_step."""
    folder = Path(folder)
    meta = json.loads((folder / "controller.json").read_text())
    if meta["mujoco_version"] != mujoco.__version__:
        raise ValueError("Checkpoint MuJoCo version differs")
    if (
        hashlib.sha256((folder / "checkpoint.npz").read_bytes()).hexdigest()
        != meta["checkpoint_sha256"]
    ):
        raise ValueError("Checkpoint checksum mismatch")
    s = controller.s
    with np.load(folder / "checkpoint.npz") as z:
        mujoco.mj_setState(
            s.model, s.data, z["integration_state"], mujoco.mjtState.mjSTATE_INTEGRATION
        )
        s.executed = z["executed"].copy()
    for name, policy in [("loco", s.loco), ("native", s.native), ("reach", s.policy)]:
        for key, value in meta["policies"][name]["attrs"].items():
            if key != "onnx_path":
                setattr(policy, key, unpack(value))
    for side, state in meta["hands"].items():
        hand = s.hands.controllers[side]
        for key, value in state["input"].items():
            setattr(hand.input, key, unpack(value))
        hand.reference = type(hand.reference)(
            *(
                unpack(state["reference"][key])
                for key in ["position", "velocity", "acceleration"]
            )
        )
        for key, value in state["attrs"].items():
            setattr(hand, key, unpack(value))
        if "poses" in state:
            hand.poses = {
                int(key): unpack(value) for key, value in state["poses"].items()
            }
    for key, value in meta["controller"]["attrs"].items():
        if key not in {"station_sha256", "repeat_sha256"}:
            setattr(controller, key, unpack(value))
    s.steps = meta["steps"]
    s.active_bottle = controller.index
    s.cargo_body = s.bottle_bodies[controller.index]
    s.cargo_geom = s.bottle_geoms[controller.index]
    s.proxy.object_body = s.cargo_body
    s.proxy.object_geom = s.cargo_geom
    s.proxy.side = controller.side
    s.sync()
    controller.start_time = float(s.data.time)
    controller.rows, controller.states = [], []
    controller.success, controller.failure = False, None
    s.initialization_audit = {
        "source": str(folder),
        "source_sha256": meta["checkpoint_sha256"],
        "physical_time_s": float(s.data.time),
        "scene": s.initialization_audit["scene"],
        "scope": "Local continuation from a saved physical boundary; requires final continuous replay from putdown",
        "physical_state_writes_after_initialization": 0,
    }
    return meta
