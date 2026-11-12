"""Run three LEFT forehand pickups from the completed-box snapshot.

python -m r2v2_deploy.tasks.three_bottle.forehand_delivery --output output/forehand
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from .forehand_initialization import initialize
from .repeat_pick_delivery import RepeatPickDelivery
from .resources import resource, verify_runtime


def load_recipe() -> dict:
    """Load the selected recipe and resolve its small wrist-reference asset."""
    recipe = json.loads(resource("forehand/recipe.json").read_text())
    recipe["measured_pick_reference_by_can"] = {
        key: str(resource(value))
        for key, value in recipe["measured_pick_reference_by_can"].items()
    }
    return recipe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=420.0)
    args = parser.parse_args()
    verify_runtime()
    assets = json.loads(resource("forehand/manifest.json").read_text())
    for name, item in assets["files"].items():
        if (
            hashlib.sha256(resource("forehand/" + name).read_bytes()).hexdigest()
            != item["sha256"]
        ):
            raise ValueError("Forehand resource checksum differs: " + name)
    recipe = load_recipe()
    world = initialize(recipe, args.output.with_suffix(".scene.xml"))
    controller = RepeatPickDelivery(world, recipe, args.output)
    report = controller.run(args.duration)
    if not report["success"]:
        raise SystemExit("Forehand delivery stopped: " + str(report["failure"]))


if __name__ == "__main__":
    main()
