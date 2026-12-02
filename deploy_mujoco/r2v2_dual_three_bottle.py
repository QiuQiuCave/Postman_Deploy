"""Run the DR025 dual-robot crate and three-bottle simulation."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"


def resolve_resources(value):
    if isinstance(value, dict):
        return {key: resolve_resources(item) for key, item in value.items()}
    if isinstance(value, list):
        return [resolve_resources(item) for item in value]
    if isinstance(value, str) and value.startswith("@repo/"):
        path = (ROOT / value[6:]).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise ValueError(f"Invalid task resource: {value}")
        return str(path)
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    from r2v2_deploy.tasks.three_bottle.dr025_loco import DR025Package
    from r2v2_deploy.tasks.three_bottle.dual_robot import run
    from r2v2_deploy.tasks.three_bottle.resources import verify_runtime

    verify_runtime()
    config = resolve_resources(json.loads((ROOT / "configs/three_bottle/dual_dr025.json").read_text()))
    policy = DR025Package(ROOT / "policy/r2v2_skills/dr025_nolinvel", independent_arms=True)
    report = run(ROOT / "scenes/dual_workcell.xml", config["bottles"], config["box"],
                 args.output.resolve(), policy)
    return 0 if report["success"] else 1


if __name__ == "__main__":
    sys.exit(main())
