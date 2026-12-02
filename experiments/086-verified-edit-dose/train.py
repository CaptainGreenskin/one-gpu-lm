"""Recreate the first fifteen registered 085 updates from the original 065 adapter."""
import argparse
import importlib.util
import json
import os
from pathlib import Path

from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import identity_digest


NAME = "086-verified-edit-dose"
EXP = Path("experiments") / NAME
JOB = Path("private") / NAME
RUN = Path("runs/q086-verified-edit-dose")
OLD = Path("private/085-verified-edit-supervision")
WORKER = Path("experiments/085-verified-edit-supervision/train.py")


def load_worker(root, design):
    if sha256(root / WORKER) != design["reused_code_sha256"][str(WORKER)]:
        raise ValueError("The registered shared training implementation changed")
    spec = importlib.util.spec_from_file_location("verified_edit_training", root / WORKER)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    worker.NAME, worker.EXP, worker.JOB, worker.RUN = NAME, EXP, JOB, RUN
    worker.DATA, worker.SOURCES, worker.BUNDLE, worker.PROTOCOL, worker.SCOPE = (
        JOB / n for n in ("training.json", "sources.json", "intake.json", "protocol.json", "verified-source-scope.json")
    )
    return worker


def compare_prefix(root, worker, design):
    engine = worker.kernel(root, design)
    previous = design["two_pass_run"]
    if sha256(root / OLD / "protocol.json") != previous["protocol_sha256"]:
        raise ValueError("The two-pass training protocol changed")
    plan = engine.read(root / OLD / "protocol.json")
    intake = engine.read(root / OLD / "intake.json")
    run = root / plan["run_directory"]
    if (sha256(run / "integrity.json") != previous["integrity_sha256"]
            or sha256(root / OLD / "intake.json") != previous["intake_sha256"]):
        raise ValueError("Expected the original audited two-pass data")
    rows, encoded, _, _ = worker.materialize(engine, root, plan, intake)
    original_ids = identity_digest([e["ids"] for e in encoded])
    original_labels = identity_digest([e["labels"] for e in encoded])
    if (original_ids != plan["inputs_sha256"] or original_labels != plan["labels_sha256"]
            or rows != engine.read(root / plan["data_path"]) or len(rows) != 120):
        raise ValueError("Could not reproduce the registered full two-pass token stream")
    n = design["total_records"]
    limited = engine.read(root / worker.BUNDLE)
    near, first, _, _ = worker.materialize(engine, root, plan, limited)
    if (len(near) != n or limited["schedule"] != intake["schedule"][:n]
            or near != rows[:n] or first != encoded[:n] or {r["epoch"] for r in near} != {1}):
        raise ValueError("Every training record, input ID and label must equal the first pass")
    return {"source_full_ids_sha256": original_ids, "source_full_labels_sha256": original_labels,
            "prefix_records_sha256": identity_digest(near), "exact_prefix_records": n,
            "ids_sha256": identity_digest([e["ids"] for e in first]),
            "labels_sha256": identity_digest([e["labels"] for e in first])}


def run(root, phase):
    design = json.loads((root / EXP / "design.json").read_bytes())
    worker = load_worker(root, design)
    if phase != "freeze":
        return worker.run(root, phase)
    proof = compare_prefix(root, worker, design)
    freeze = worker.run(root, phase)
    if any(freeze[k] != proof[k] for k in ("ids_sha256", "labels_sha256")):
        raise ValueError("The frozen checkpoint uses different training labels or inputs")
    return {**freeze, **proof}


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("freeze", "train", "audit"))
    cli.add_argument("--root", type=Path, required=True)
    args = cli.parse_args()
    print(json.dumps(run(args.root.resolve(), args.phase), allow_nan=False))
