"""Replace only whole-program replay examples in the registered two-pass training recipe."""
import argparse
import importlib.util
import json
import os
from pathlib import Path

from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import identity_digest


NAME = "088-interface-demonstration-replay"
EXP = Path("experiments") / NAME
JOB = Path("private") / NAME
RUN = Path("runs/q088-interface-replay")
OLD = Path("private/085-verified-edit-supervision")
IMPLEMENTATION = Path("experiments/085-verified-edit-supervision/train.py")


def worker_for(root, design):
    if sha256(root / IMPLEMENTATION) != design["reused_code_sha256"][str(IMPLEMENTATION)]:
        raise ValueError("Use the registered two-pass trainer")
    spec = importlib.util.spec_from_file_location("interface_replay_trainer", root / IMPLEMENTATION)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    worker.NAME, worker.EXP, worker.JOB, worker.RUN = NAME, EXP, JOB, RUN
    worker.DATA, worker.SOURCES, worker.BUNDLE, worker.PROTOCOL, worker.SCOPE = (
        JOB / n for n in ("training.json", "sources.json", "intake.json", "protocol.json", "verified-source-scope.json")
    )
    return worker


def compare_records(root, worker, engine, design):
    prior = design["two_pass_control"]
    if sha256(root / OLD / "protocol.json") != prior["protocol_sha256"] or sha256(root / OLD / "intake.json") != prior["intake_sha256"]:
        raise ValueError("The original control changed")
    plan = engine.read(root / OLD / "protocol.json")
    original = engine.read(root / OLD / "intake.json")
    candidate = engine.read(root / worker.BUNDLE)
    old_rows, control, _, _ = worker.materialize(engine, root, plan, original)
    new_rows, tested, _, _ = worker.materialize(engine, root, plan, candidate)
    if (identity_digest([r["ids"] for r in control]) != prior["ids_sha256"]
            or identity_digest([r["labels"] for r in control]) != prior["labels_sha256"]
            or old_rows != engine.read(root / plan["data_path"]) or len(tested) != design["total_records"]):
        raise ValueError("Reproduce the complete original two-pass exposure")
    changed = []
    for i, (old_row, new_row, a, b) in enumerate(zip(old_rows, new_rows, control, tested, strict=True), 1):
        if old_row == new_row and a == b:
            continue
        if (i % 4 != 3 or old_row["label_mode"] != "retain" or new_row["label_mode"] != "retain"
                or a["ids"] == b["ids"] or old_row["epoch"] != new_row["epoch"]
                or new_row["provenance"].get("source_study") != "087"
                or new_row["provenance"]["source_commit"] != design["source_087_revision"]["revision"]):
            raise ValueError("Only registered standalone replay programs may differ")
        changed.append(i)
    if changed != design["changed_replay_positions"]:
        raise ValueError("A planned replacement was skipped or an extra record changed")
    return {"changed_replay_positions": changed, "identical_original_records": len(control)-len(changed),
            "inputs_sha256": identity_digest([r["ids"] for r in tested]),
            "labels_sha256": identity_digest([r["labels"] for r in tested])}


def freeze(root, worker, design):
    engine = worker.kernel(root, design)
    comparison = compare_records(root, worker, engine, design)
    # The intermediate recipe preserves the original source review before adding the newly generated demonstrations.
    worker.PROTOCOL = JOB / "two-pass-protocol.json"
    worker.SCOPE = JOB / "two-pass-source-scope.json"
    initial = worker.freeze(engine, root, design)
    scoped = engine.read(root / worker.SCOPE)
    note = design["source_087_revision"]
    project = "CaptainGreenskin/one-gpu-lm"
    entry = scoped["sources"][project]
    if entry["license"] != "MIT" or note["notices"] != {"LICENSE": sha256(root / "LICENSE")}:
        raise ValueError("The recorded source revision must have the reviewed project notice")
    if note["revision"] not in {r["revision"] for r in entry["revisions"]}:
        entry["revisions"].append(note)
    scope = JOB / "verified-source-scope.json"
    engine.preserve(root / scope, scoped)
    protocol = engine.read(root / worker.PROTOCOL)
    protocol["training_review_seed_path"] = str(scope)
    protocol["kind"] = "verified_interface_demonstration_replay"
    extra = (scope, worker.PROTOCOL, IMPLEMENTATION)
    protocol["frozen_files"].update({str(p): sha256(root / p) for p in extra})
    final = JOB / "protocol.json"
    engine.preserve(root / final, protocol)
    if any(initial[k] != comparison[k] for k in ("inputs_sha256", "labels_sha256")):
        raise ValueError("The optimizer must receive the compared token stream")
    return {**initial, **comparison, "protocol_sha256": sha256(root / final)}


def run(root, phase):
    design = json.loads((root / EXP / "design.json").read_bytes())
    worker = worker_for(root, design)
    return freeze(root, worker, design) if phase == "freeze" else worker.run(root, phase)


if __name__ == "__main__":
    os.umask(0o077)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("freeze", "train", "audit"))
    cli.add_argument("--root", type=Path, required=True)
    args = cli.parse_args()
    print(json.dumps(run(args.root.resolve(), args.phase), allow_nan=False))
