"""Seated closure and measured wrist-to-can trajectory feedback."""

import hashlib
import shutil
import json
from pathlib import Path
import mujoco
import numpy as np
from . import geometry, natural_idle
from .forehand_phases import PICK_PHASES


def object_feedback(self, target):
    relation = np.linalg.inv(self.object_frame()) @ self.s.held_goals()[self.side_index]
    return target @ relation


def lift_goal_override(self, elapsed, duration):
    if ((self.completed or self.candidate.get('first_measured_reference', False))
            and self.phase in PICK_PHASES and self.pick_reference_path()):
        if getattr(self, "measured_ref_path", None) != self.pick_reference_path():
            with np.load(self.pick_reference_path()) as z:
                self.measured_reference = {k: z[k].copy() for k in z.files}
            self.measured_ref_path = self.pick_reference_path()
        ref = self.measured_reference
        ids = np.flatnonzero(ref["phase"] == self.phase)
        if len(ids):
            start = float(ref["time_s"][ids[0]])
            stamp = start + min(elapsed, duration)
            j = int(
                np.clip(np.searchsorted(ref["time_s"][ids], stamp), 0, len(ids) - 1)
            )
            k = ids[j]
            self.grasp_q = ref["arm_qpos"][k].copy()
            posture_delta = self.candidate.get('descending_arm_prior_delta_by_can', {}).get(str(self.index))
            if posture_delta is not None and self.phase == 'DESCEND':
                delta = np.asarray(posture_delta, dtype=float)
                if delta.shape != (7,) or not np.isfinite(delta).all() or np.max(abs(delta)) > .5:
                    raise ValueError('Descending IK prior adjustment exceeds .5rad')
                # Only the numerical redundancy preference changes. The world
                # wrist target, online IK and actuator limits remain in force.
                self.grasp_q += natural_idle.blend(elapsed/3.)*delta
            target = ref["wrist"][k].copy()
            target[:3, 3] += self.reference_shift
            local_offset = np.array(
                self.candidate.get("reference_wrist_local_offset_by_can", {}).get(
                    str(self.index), [0.0, 0.0, 0.0]
                )
            )
            target[:3, 3] += target[:3, :3] @ local_offset
            if self.phase == "PREPARE_ABOVE":
                target = ref["wrist"][ids[-1]].copy()
                target[:3, 3] += self.reference_shift
                target[:3, 3] += target[:3, :3] @ local_offset
                target = geometry.mix_transform(
                    self.from_goal, target, geometry.smoothstep(elapsed / duration)
                )
            return target
    if self.phase == "CLOSE" and self.close_reference():
        return geometry.mix_transform(
            self.from_goal,
            self.seated_close_goal,
            geometry.smoothstep(elapsed / duration),
        )
    if self.phase != "EXTRACT" or not self.completed or (not False):
        return None
    reference = geometry.mix_transform(
        self.lift_object_from,
        self.lift_object_goal,
        geometry.smoothstep(elapsed / duration),
    )
    return self.object_feedback(reference)
