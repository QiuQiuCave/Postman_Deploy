"""Decode numeric policy and controller snapshot values."""

from pathlib import Path
import numpy as np


def unpack(value):
    if isinstance(value, list):
        return [unpack(x) for x in value]
    if isinstance(value, dict):
        if "_array" in value:
            return np.array(value["_array"], dtype=value["dtype"])
        if "_tuple" in value:
            return tuple(unpack(x) for x in value["_tuple"])
        if "_path" in value:
            return Path(value["_path"])
        return {k: unpack(v) for k, v in value.items()}
    return value
