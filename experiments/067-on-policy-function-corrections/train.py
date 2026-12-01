"""Run the same DPO implementation as 065 starting from its completed adapter."""

import argparse
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path


EXPERIMENT = Path("experiments/067-on-policy-function-corrections")
PARENT = Path("experiments/065-observed-function-dpo")
JOB = Path("private") / EXPERIMENT.name
RUN = Path("runs/q067-on-policy-function-corrections")


def main(root, phase):
    source = root / PARENT / "train.py"
    recipe = json.loads((root / EXPERIMENT / "recipe.json").read_bytes())
    if sha256(source.read_bytes()).hexdigest() != recipe["published_trainer_sha256"]:
        raise ValueError("The DPO implementation differs from the registered parent trainer.")
    spec = importlib.util.spec_from_file_location("parent_dpo_trainer", source)
    code = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(code)
    code.NAME, code.EXPERIMENT, code.JOB, code.RUN = EXPERIMENT.name, EXPERIMENT, JOB, RUN
    code.PARENT = Path("private") / PARENT.name / "protocol.json"
    if phase == "freeze":
        return code.freeze(root)
    protocol = root / JOB / "protocol.json"
    plan, identity = code.read(protocol), code.sha256(protocol)
    publication = code.read(root / JOB / "publication.json")
    code.check(plan["candidate"] == EXPERIMENT.name and plan["run_directory"] == str(RUN)
               and all(recipe[key] == value for key, value in plan["recipe"].items())
               and publication["protocol_sha256"] == identity and publication["anonymous_files_verified"]
               and publication["ci_conclusion"] == "success", "Require the published training recipe.")
    runtime, profile, rows, pairs = code.materialize(root, plan)
    if phase == "train":
        return code.train(root, plan, identity, runtime, profile, rows, pairs)
    return code.audit(root, plan, identity, profile, rows)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("freeze", "train", "audit"))
    cli.add_argument("--root", type=Path, required=True)
    args = cli.parse_args()
    print(json.dumps(main(args.root.resolve(), args.phase), allow_nan=False), flush=True)
