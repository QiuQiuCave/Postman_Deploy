"""Restore the completed-box snapshot and apply the selected workbench layout."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from .resources import resource
from .workflow import Workflow
from .forehand_state import unpack


def prepare_scene(destination: Path) -> Path:
    """Resolve mesh/texture paths inside this checkout; geometry is unchanged."""
    source = resource("forehand/scene.xml")
    tree = ET.parse(source)
    tree.getroot().find("compiler").set("meshdir", str(resource("meshes")))
    for texture in tree.getroot().findall("./asset/texture"):
        if texture.get("file"):
            texture.set(
                "file", str(resource("textures/" + Path(texture.get("file")).name))
            )
    destination.parent.mkdir(parents=True, exist_ok=True)
    tree.write(destination, encoding="unicode")
    return destination


def initialize(recipe: dict, scene_path: Path) -> Workflow:
    """Initialize once; all later robot and object motion is physical simulation."""
    world = Workflow(scene_path=prepare_scene(scene_path))
    checkpoint = resource("forehand/putdown.npz")
    exact = json.loads(resource("forehand/putdown_controller.json").read_text())
    if exact["mujoco_version"] != mujoco.__version__:
        raise RuntimeError("Use the pinned three-bottle numerical environment")
    identity = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if identity != exact["checkpoint_sha256"]:
        raise ValueError("Completed-box checkpoint checksum differs")
    with np.load(checkpoint) as saved:
        mujoco.mj_setState(
            world.model,
            world.data,
            saved["integration_state"],
            mujoco.mjtState.mjSTATE_INTEGRATION,
        )
        world.executed = saved["executed"].copy()
        fingers = json.loads(str(saved["metadata_json"]))["fingers"]
    for name, policy in [
        ("loco", world.loco),
        ("reach", world.policy),
        ("native", world.native),
    ]:
        for key, value in exact["policies"][name]["attrs"].items():
            setattr(policy, key, unpack(value))
    for side, saved in fingers.items():
        hand = world.hands.controllers[side]
        for key, value in saved["input"].items():
            setattr(hand.input, key, value)
        for key in ["command", "command_changes", "finished"]:
            setattr(hand, key, saved[key])
        hand.reference = type(hand.reference)(
            *(
                np.array(saved["reference"][key])
                for key in ["position", "velocity", "acceleration"]
            )
        )
    world.steps = int(round(float(world.data.time) / world.model.opt.timestep))
    world.sync()
    crate_rotation = world.scratch.xmat[world.crate_body].reshape(3, 3).copy()
    for body in [world.crate_body] + world.bottle_bodies:
        address = world.model.jnt_qposadr[world.model.body_jntadr[body]]
        world.data.qpos[address + 2] += recipe["table_top"] - 0.98
    for index, sign in [(0, 0), (1, 1), (2, -1)]:
        address = world.model.jnt_qposadr[
            world.model.body_jntadr[world.bottle_bodies[index]]
        ]
        delta = np.array([0.0, sign * (recipe["bottle_spacing"] - 0.10), 0.0])
        world.data.qpos[address : address + 3] += crate_rotation @ delta
    mujoco.mj_forward(world.model, world.data)
    world.sync()
    world.policy.q_des = world.executed.copy()
    world.native.q_des = world.executed.copy()
    world.initialization_audit = {
        "source": str(checkpoint),
        "source_sha256": identity,
        "physical_time_s": float(world.data.time),
        "robot_joint_state_and_loco_history_restored": True,
        "prop_scene_adaptation_before_first_step": True,
        "scene": {
            key: recipe[key]
            for key in [
                "table_top",
                "table_thickness",
                "crate_length",
                "crate_width",
                "crate_height",
                "crate_center_offset_y",
                "bottle_spacing",
                "shelf_top",
            ]
        },
    }
    return world
