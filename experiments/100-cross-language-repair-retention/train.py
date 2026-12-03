"""Warm-start from the recovered 098 adapter using witnessed corrections and retained answers."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import runpy

from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import identity_digest
from one_gpu_lm.evaluation.sandbox import extract_code
from one_gpu_lm.verified.continuation_training import unchanged


NAME = "100-cross-language-repair-retention"
EXP, JOB = Path("experiments")/NAME, Path("private")/NAME
RUN = Path("runs/q100-cross-language-repair-retention")
SHARED = Path("experiments/094-multilingual-repair-sft/train.py")
PARENT = Path("private/098-native-contract-supervision/protocol.json")
DATA, SOURCES, BUNDLE, PROTOCOL, SCOPE = (JOB/p for p in (
    "training.json","sources.json","intake.json","protocol.json","verified-source-scope.json"))


def verify_sources(select, intake, previous, parent, design):
    export = intake["verified_examples"]
    if (identity_digest(export) != design["training_export_content_sha256"] or
            export["reserved_in_export"] != 0 or export["formal_final_accesses"] != 0):
        raise ValueError("Use the reviewed, training-only source export")
    actions = intake["action_order"]
    if actions != previous["action_order"] or any(intake["sources"][k] != previous["sources"][k] for k in actions):
        raise ValueError("Restore all ten previously executed repository actions in order")
    population = export["population"]
    for record in population.values():
        if record["corpus"] == "093" and record["slot"] in (1,11,17):
            raise ValueError("Reserved collection tasks cannot contribute")
    schedule = select(population,actions)
    keys = {r["source"] for r in schedule if r["labels"] != "action"}
    if schedule != intake["schedule"] or keys != set(export["selected"]) or keys | set(actions) != set(intake["sources"]):
        raise ValueError("Restore the complete predetermined repair and retention schedule")
    for key, proof in export["selected"].items():
        row = intake["sources"][key]
        meta = population[key]
        p = row["provenance"]
        if (any(proof[k] != v for k,v in meta.items()) or row["language"] != meta["language"]
                or row["repository"] != p["repository"] or row["repository"] not in parent.review["sources"]
                or (p["split"],p["training_allowed"],p["executed"]) != ("train",True,True)
                or p["student_response_sha256"] != proof["parent_response_sha256"]
                or p["native_receipt_sha256"] != proof["positive_native_sha256"]
                or identity_digest(extract_code(row["target"])) != proof["positive_code_sha256"]
                or identity_digest(row["target_ids"]) != proof["positive_ids_sha256"]):
            raise ValueError("The student receipt, verified target or source attribution changed")
        if proof["corpus"] == "099":
            if p["oracle_only"] not in [{k:src[k] for k in ("repository","revision","license","license_sha256")}
                                         for src in export["oracle_sources"].values()]:
                raise ValueError("Preserve training-oracle source and license metadata")
        if proof["role"] == "repair":
            wrong = row["competing_ids"]
            if (len(wrong)!=1 or identity_digest(wrong[0])!=proof["parent_ids_sha256"]
                    or proof["parent_code_sha256"]==proof["positive_code_sha256"]):
                raise ValueError("Require the real model error and a distinct passing program")
        elif ("competing_ids" in row or proof["parent_ids_sha256"]!=proof["positive_ids_sha256"]
              or proof["positive_native_sha256"]!=proof["parent_native_sha256"]):
            raise ValueError("A retention answer must be the parent's actual successful program")


def run(root, phase):
    design=json.loads((root/EXP/"design.json").read_bytes())
    for path in (SHARED, EXP/"selection.py"):
        if sha256(root/path) != design["reused_code_sha256"][str(path)]:
            raise ValueError("Registered training or selection code changed")
    select=runpy.run_path(str(root/EXP/"selection.py"))["select"]
    spec=importlib.util.spec_from_file_location("multilingual_warm_start",root/SHARED)
    shared=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shared)
    shared.NAME,shared.EXP,shared.JOB,shared.RUN,shared.PARENT=NAME,EXP,JOB,RUN,PARENT
    shared.DATA,shared.SOURCES,shared.BUNDLE,shared.PROTOCOL,shared.SCOPE=DATA,SOURCES,BUNDLE,PROTOCOL,SCOPE
    shared.checked_sources=lambda intake,old,parent,design:verify_sources(select,intake,old,parent,design)
    worker,engine=shared.workers(root,design)
    if engine.PROTOCOL != PROTOCOL:
        raise ValueError("Check the protocol used by the actual optimizer and integrity auditor")
    if phase=="freeze":
        return shared.freeze(root,worker,engine,design)
    plan=engine.read(root/PROTOCOL)
    receipt=engine.read(root/JOB/"publication.json")
    expected=sha256(root/PROTOCOL)
    if (expected!=receipt["protocol_sha256"] or not unchanged(root,plan["frozen_files"])
            or not receipt["anonymous_files_verified"] or receipt["ci_conclusion"]!="success"):
        raise ValueError("Use only the preregistered optimizer and frozen data")
    rows,encoded,runtime,profile=worker.materialize(engine,root,plan,engine.read(root/BUNDLE))
    if (rows!=engine.read(root/DATA) or identity_digest([e["ids"] for e in encoded])!=plan["inputs_sha256"]
            or identity_digest([e["labels"] for e in encoded])!=plan["labels_sha256"]):
        raise ValueError("Restore every original token and label")
    if phase=="train":
        out=engine.train(root,plan,rows,runtime,profile,encoded)
        path=root/RUN/"result.json"
    else:
        out=engine.audit(root,dict(plan,parent_review_path=plan["training_review_seed_path"]),rows,profile,encoded)
        path=root/RUN/"integrity.json"
    if engine.read(path)["protocol_sha256"] != expected:
        raise ValueError("Physical completion must match the published protocol")
    return out


if __name__ == "__main__":
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","train","audit"))
    parser.add_argument("--root",required=True,type=Path)
    args=parser.parse_args()
    print(json.dumps(run(args.root.resolve(),args.phase),allow_nan=False),flush=True)
