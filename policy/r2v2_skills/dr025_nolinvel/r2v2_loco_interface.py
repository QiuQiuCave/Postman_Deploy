"""Sensor-driven reference interface. Runtime dependencies: NumPy and ONNX Runtime.

No motor communication, physics engine, training framework or velocity estimator.
Call step once per 20 ms; company code owns timing, telemetry validity and control.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

TERMS = (
  ("base_ang_vel", 3),
  ("projected_gravity", 3),
  ("joint_pos", 28),
  ("joint_vel", 28),
  ("actions", 14),
  ("command", 3),
  ("base_pose_command", 3),
)


def vector(value, width, name, dtype=np.float32):
  result = np.asarray(value, dtype=dtype)
  if result.shape != (width,) or not np.isfinite(result).all():
    raise ValueError(f"{name} must be a finite vector of length {width}")
  return result.copy()


def sha256(path):
  with Path(path).open("rb") as stream:
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
      digest.update(chunk)
    return digest.hexdigest()


def validate_manifest(manifest):
  """Reject changes to this version's sensor/action semantics explicitly."""
  expected_history = {
    "length": 10,
    "order": "term-major,oldest-to-newest",
    "reset": "repeat_first_observation",
    "terms": [{"name": name, "width": width} for name, width in TERMS],
  }
  if (
    manifest.get("schema_version") != 1
    or manifest.get("history") != expected_history
    or manifest.get("quaternion_order") != "wxyz"
    or manifest.get("normalization", {}).get("embedded") is not True
    or manifest.get("policy_dt") != 0.02
    or manifest.get("action_scale") != 0.25
  ):
    raise ValueError("Unsupported manifest history, normalization or control contract")
  names = manifest["joint_names"]
  if len(names) != 28 or len(set(names)) != 28:
    raise ValueError("Expected 28 unique joint names")
  action = manifest["action_joint_indices"]
  held = manifest["held_joint_indices"]
  if (
    len(action) != 14
    or len(held) != 14
    or any(type(i) is not int for i in action + held)
    or sorted(action + held) != list(range(28))
  ):
    raise ValueError("Action and held joint indices must partition all 28 joints")
  for key in ("default_joint_pos", "default_joint_vel", "stiffness", "damping"):
    vector(manifest[key], 28, key, np.float64)
  defaults = np.asarray(manifest["default_joint_pos"])
  refs = vector(manifest["held_joint_references"], 14, "held_joint_references")
  if not np.allclose(defaults[held], refs, atol=1e-7, rtol=0):
    raise ValueError("Held joint references must match the trained default pose")
  if np.any(np.asarray(manifest["default_joint_vel"]) != 0):
    raise ValueError("This interface requires zero default joint velocities")
  if np.any(np.asarray(manifest["stiffness"]) < 0) or np.any(
    np.asarray(manifest["damping"]) < 0
  ):
    raise ValueError("Negative PD gains")
  if not np.array_equal(manifest["base_pose_command"], [0.82, 0, 0]):
    raise ValueError("This version holds base_pose_command at [0.82,0,0]")
  clip = manifest.get("clip_actions")
  if clip is not None and (not np.isfinite(clip) or clip <= 0):
    raise ValueError("Invalid action clipping")
  transforms = manifest["observation_transforms"]
  if set(transforms) != {name for name, _ in TERMS}:
    raise ValueError("Missing observation transforms")
  # A changed transform requires a new version, not an implicit deployment change.
  if any(value != {"scale": None, "clip": None} for value in transforms.values()):
    raise ValueError("This version expects unscaled, unclipped raw observations")


class LocoInterface:
  """Joint-space feedback in; full-body joint-space targets out in caller order.

  Feedback quaternion rotates base_link vectors into a world frame with +Z up.
  Gyro is already expressed in base_link axes, rad/s. Joint feedback uses URDF
  zero/direction, radians and rad/s, including virtual parallel-ankle coordinates.
  """

  def __init__(self, package, joint_names, *, quaternion_order):
    from onnxruntime import InferenceSession, SessionOptions

    self.package = Path(package)
    self.manifest = json.loads((self.package / "manifest.json").read_text())
    validate_manifest(self.manifest)
    expected_names = self.manifest["joint_names"]
    self.joint_names = list(joint_names)
    if len(self.joint_names) != 28 or set(self.joint_names) != set(expected_names):
      raise ValueError("Feedback joint names must match all 28 manifest joints")
    if quaternion_order not in ("wxyz", "xyzw"):
      raise ValueError("Specify quaternion_order explicitly: wxyz or xyzw")
    self.quaternion_order = quaternion_order
    self.to_policy = [self.joint_names.index(name) for name in expected_names]
    self.to_caller = [expected_names.index(name) for name in self.joint_names]
    options = SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    self.session = InferenceSession(
      str(self.package / self.manifest["policy"]),
      sess_options=options,
      providers=["CPUExecutionProvider"],
    )
    inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
    if (
      len(inputs) != 1
      or len(outputs) != 1
      or inputs[0].name != "obs"
      or outputs[0].name != "actions"
      or inputs[0].type != "tensor(float)"
      or outputs[0].type != "tensor(float)"
      or len(inputs[0].shape) != 2
      or len(outputs[0].shape) != 2
      or inputs[0].shape[-1] != 820
      or outputs[0].shape[-1] != 14
    ):
      raise ValueError("Expected float32 obs[batch,820] -> actions[batch,14]")
    self.reset()

  def reset(self):
    """On policy entry, not on each stop/start or velocity command change."""
    self.history = {}
    self.last_action = np.zeros(14, dtype=np.float32)
    self.last_observation = None

  def build_observation(
    self, *, joint_pos, joint_vel, base_ang_vel, base_quat, command
  ):
    quat = vector(base_quat, 4, "base_quat", np.float64)
    norm = np.linalg.norm(quat)
    if not np.isfinite(norm) or norm < 1e-8:
      raise ValueError("Invalid quaternion norm")
    quat /= norm
    if self.quaternion_order == "xyzw":
      quat = quat[[3, 0, 1, 2]]
    w, x, y, z = quat
    gravity = np.array(
      [2 * (w * y - x * z), -2 * (y * z + w * x), 2 * (x * x + y * y) - 1]
    )
    values = {
      "base_ang_vel": base_ang_vel,
      "projected_gravity": gravity,
      "joint_pos": vector(joint_pos, 28, "joint_pos", np.float64)[self.to_policy]
      - np.asarray(self.manifest["default_joint_pos"]),
      "joint_vel": vector(joint_vel, 28, "joint_vel", np.float64)[self.to_policy]
      - np.asarray(self.manifest["default_joint_vel"]),
      "actions": self.last_action,
      "command": command,
      "base_pose_command": self.manifest["base_pose_command"],
    }
    # Validate the whole sample before mutating any history buffer.
    frames = {name: vector(values[name], width, name) for name, width in TERMS}
    for name, frame in frames.items():
      previous = self.history.get(name)
      self.history[name] = (
        np.repeat(frame[None], 10, axis=0)
        if previous is None
        else np.concatenate((previous[1:], frame[None]), axis=0)
      )
    observation = np.concatenate([self.history[name].reshape(-1) for name, _ in TERMS])[
      None
    ]
    self.last_observation = observation.copy()
    return observation

  def decode_action(self, action):
    action = vector(action, 14, "action")
    clip = self.manifest.get("clip_actions")
    if clip is not None:
      action = np.clip(action, -clip, clip)
    target = np.asarray(self.manifest["default_joint_pos"], dtype=np.float64).copy()
    target[self.manifest["action_joint_indices"]] += (
      self.manifest["action_scale"] * action
    )
    self.last_action = action.copy()
    return {
      "joint_names": self.joint_names.copy(),
      "des_q": target[self.to_caller],
      "des_dq": np.zeros(28),
      "kp": np.asarray(self.manifest["stiffness"])[self.to_caller].copy(),
      "kd": np.asarray(self.manifest["damping"])[self.to_caller].copy(),
      "tau_ff": np.zeros(28),
    }

  def step(self, **state):
    """Run exactly one policy tick; return targets, never send them to motors."""
    observation = self.build_observation(**state)
    try:
      action = np.asarray(
        self.session.run(["actions"], {"obs": observation})[0], dtype=np.float32
      )
      if action.shape != (1, 14):
        raise ValueError("Expected actions[1,14]")
      return self.decode_action(action[0])
    except Exception:
      self.reset()
      raise
