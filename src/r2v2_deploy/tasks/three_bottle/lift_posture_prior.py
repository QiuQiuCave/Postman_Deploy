"""Reuse a successful elbow posture as an IK prior while keeping current wrist goals.

These seven angles select a redundant IK solution. They never write simulator
state or replace the closed-loop wrist target and actuator limits.
"""
from functools import lru_cache
from pathlib import Path
import hashlib
import numpy as np
from .natural_idle import blend


@lru_cache(maxsize=4)
def load(path, expected_sha256):
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError('Lift posture reference checksum differs')
    with np.load(path, allow_pickle=False) as data:
        phase = data['phase'].copy()
        elapsed = data['elapsed_s'].copy()
        q = data['arm_qpos'].copy()
    if q.shape != (len(phase), 7) or elapsed.shape != phase.shape or not np.isfinite(q).all() or not np.isfinite(elapsed).all():
        raise ValueError('Invalid lift posture reference')
    return phase, elapsed, q


def reference(c, elapsed, default):
    config = c.candidate.get('lift_posture_prior_by_can', {}).get(str(c.index))
    if not config or c.phase not in {'PROBE', 'EXTRACT'}:
        return default.copy()
    phase, time, angles = load(config['path'], config['sha256'])
    ids = np.flatnonzero(phase == c.phase)
    if len(ids) < 2 or np.any(np.diff(time[ids]) <= 0):
        raise ValueError('Missing or nonmonotone lift phase')
    offset = np.asarray(config.get('offset_rad', [0.]*7))
    if offset.shape != (7,) or not np.isfinite(offset).all() or np.linalg.norm(offset) > .4:
        raise ValueError('Lift posture offset exceeds finite planning bound')
    q = np.array([np.interp(elapsed, time[ids], angles[ids,j]) for j in range(7)])+offset
    if c.phase == 'PROBE':
        q = default+blend(elapsed/1.)*(q-default)
    return q
