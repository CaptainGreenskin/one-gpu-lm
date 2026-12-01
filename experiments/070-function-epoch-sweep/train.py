"""Train independent 1-, 2- and 4-epoch runs from the same restored 065 adapter."""

import argparse
from collections import Counter
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path


NAME = "070-function-epoch-sweep"
EXPERIMENT = Path("experiments") / NAME
ENGINE = Path("experiments/066-multilingual-function-practice/train.py")
PRIOR = Path("private/069-grounded-function-distillation/protocol.json")
EPOCHS = (1, 2, 4)


def directories(epochs):
    if epochs not in EPOCHS:
        raise ValueError("Unregistered training duration")
    return Path(f"private/{NAME}-{epochs}"), Path(f"runs/q070-epochs-{epochs}")


def load_engine(root, design, epochs):
    filename = root / ENGINE
    if sha256(filename.read_bytes()).hexdigest() != design["reference_trainer_sha256"]:
        raise ValueError("The warm-start implementation differs from the registration")
    spec = importlib.util.spec_from_file_location("registered_function_trainer", filename)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    job, run = directories(epochs)
    engine.NAME, engine.EXP, engine.JOB, engine.RUN = NAME, EXPERIMENT, job, run
    engine.DATA, engine.SOURCES = job / "training.json", job / "sources.json"
    engine.PROTOCOL, engine.BUNDLE = job / "protocol.json", job / "intake.json"
    return engine


def freeze(root, engine, design, epochs):
    c = engine
    prior = c.read(root / PRIOR)
    old = c.read(root / prior["data_path"])
    batch = c.read(root / c.BUNDLE)
    admission, functions = batch["cpu_admission"], batch["functions"]
    check = c.check
    check(c.sha256(root / PRIOR) == design["prior_curriculum_protocol_sha256"] and
          c.unchanged(root, prior["frozen_files"]) and prior["recipe"] == design["recipe"],
          "Use the hash-pinned 069 schedule and optimizer settings")
    check(c.sha256(root / c.BUNDLE) == design["intake_sha256"] and
          c.sha256(root / c.PARENT) == design["parent_protocol_sha256"] and
          c.identity_digest([r["id"] for r in old]) == design["one_pass_order_sha256"] == prior["order_sha256"],
          "Check the corrected intake and the unchanged order of the original records")
    parent_adapter = Path(c.read(root / c.PARENT)["run_directory"]) / "private" / "adapter"
    check(Path(prior["adapter_path"]) == parent_adapter and
          all(c.sha256(root / prior["adapter_path"] / n) == h for n,h in design["parent_adapter_sha256"].items()),
          "All three durations must start from 065")
    corrected = {r["id"]:r for r in functions}
    check(admission["verified_records"] == len(corrected) == design["functions_per_epoch"] and
          admission["inputs_sha256"] == design["function_sha256"] and
          admission["source_review_sha256"] == design["rights_sha256"] and
          admission["native_assertions"] == design["native_training_assertions"] and
          admission["final_test_accesses"] == admission["optimizer_updates"] == 0 and
          not batch["rights"]["approved_for_weight_publication"], "Use the complete training-only native admission")
    one_pass = []
    changes = 0
    for r in old:
        if r["record_group_kind"] == "standalone_function_code":
            target = corrected[r["id"]]
            check(r["messages"] == [{"role":"user","content":target["prompt"]}] and
                  r["provenance"] == target["provenance"] and target["split"] == "train",
                  "Keep each original single-turn prompt and its source")
            changes += r["target"] != target["target"]
            r = dict(r, target=target["target"])
        one_pass.append(r)
    check(len(one_pass) == len({r["id"] for r in one_pass}) == design["records_per_epoch"] and
          changes == design["corrected_targets"] and c.identity_digest(one_pass) == design["corrected_ordered_records_sha256"],
          "Only the two checked implementations may differ within an epoch")
    rows = one_pass * epochs
    sources = dict(c.read(root / prior["sources_path"]), grounded_source_review_sha256=design["rights_sha256"],
                   function_admission=c.identity_digest(admission), order_sha256=c.identity_digest([r["id"] for r in rows]),
                   source_counts=dict(Counter(r["provenance"]["repository"] for r in rows)),
                   epochs=epochs, distinct_records=len(one_pass))
    with c.single_writer(root / c.JOB / "intake.lock"):
        c.preserve(root / c.DATA, rows)
        c.preserve(root / c.SOURCES, sources)
        checked = [EXPERIMENT/"train.py", EXPERIMENT/"design.json", ENGINE, PRIOR, c.DATA, c.SOURCES, c.BUNDLE]
        plan = dict(prior, candidate=NAME, run_directory=str(c.RUN), data_path=str(c.DATA), sources_path=str(c.SOURCES),
                    recipe=design["recipe"], epochs=epochs, expected_records=len(rows), optimizer_updates=len(rows)//4,
                    order_sha256=sources["order_sha256"],
                    frozen_files={**prior["frozen_files"], **{str(p):c.sha256(root/p) for p in checked}})
        _, _, encoded = c.materialize(root, plan, rows)
        c.preserve(root / c.PROTOCOL, plan)
    return {"protocol_sha256":c.sha256(root/c.PROTOCOL),"design_sha256":c.sha256(root/EXPERIMENT/"design.json"),
            "epochs":epochs,"training_records":len(rows),"input_tokens":sum(len(e["ids"]) for e in encoded),
            "supervised_tokens":sum(e["supervised_tokens"] for e in encoded),"registered_updates":plan["optimizer_updates"]}


def main(root, epochs, phase):
    design = json.loads((root / EXPERIMENT / "design.json").read_bytes())
    core = load_engine(root, design, epochs)
    if phase == "freeze":
        return freeze(root, core, design, epochs)
    plan = core.read(root / core.PROTOCOL)
    publication = core.read(root / core.JOB / "publication.json")
    core.check(plan["epochs"] == epochs and plan["candidate"] == NAME and plan["run_directory"] == str(core.RUN) and
               publication["protocol_sha256"] == core.sha256(root/core.PROTOCOL) and publication["anonymous_files_verified"]
               and publication["ci_conclusion"] == "success" and core.unchanged(root,plan["frozen_files"]),
               "Use this duration's registered training protocol")
    rows = core.read(root / core.DATA)
    runtime, profile, encoded = core.materialize(root, plan, rows)
    if phase == "train":
        return core.train(root, plan, rows, runtime, profile, encoded)
    return core.audit(root, plan, rows, profile, encoded)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze","train","audit"))
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--epochs", required=True, type=int, choices=EPOCHS)
    args = parser.parse_args()
    print(json.dumps(main(args.root.resolve(),args.epochs,args.phase),allow_nan=False),flush=True)
