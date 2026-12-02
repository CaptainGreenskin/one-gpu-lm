"""Reconstruct the matched training-program measurements from the public per-program table."""
from collections import Counter
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MODELS = ("065", "085", "088")
GROUPS = {"taught": 6, "prior_success": 5, "remaining_error": 3}


def flag(value):
    if value not in ("True", "False"):
        raise ValueError(f"Unexpected boolean value {value!r}")
    return value == "True"


def summarize(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    paired = {(row["model"], row["slot"]): row for row in rows}
    slots = sorted({r["slot"] for r in rows}, key=int)
    assert len(slots) == 14 and len(rows) == len(paired) == 42
    assert set(paired) == {(m, i) for m in MODELS for i in slots}
    assert Counter(paired["065",i]["group"] for i in slots) == GROUPS
    for i in slots:
        assert len({(paired[m,i]["group"], paired[m,i]["language"], paired[m,i]["input_tokens"]) for m in MODELS}) == 1
    origins = Counter((r["model"],r["origin"]) for r in rows)
    assert origins == {("065","restored"):14, ("085","restored"):2, ("085","new"):12, ("088","new"):14}
    for r in rows:
        original, extra = int(r["original_cases_passed"]), int(r["additional_cases_passed"])
        assert 0 <= original <= 10 and 0 <= extra <= 24
        assert flag(r["passed"]) == (original == 10 and extra == 24)
        assert 0 < int(r["input_tokens"]) <= 8192 and 0 <= int(r["output_tokens"]) <= 512
        if r["group"] == "taught":
            assert not flag(r["exact_demonstration_tokens"]) or flag(r["exact_demonstration_code"])
        else:
            assert r["exact_demonstration_code"] == r["exact_demonstration_tokens"] == ""
    groups = {}
    for name in (*GROUPS, "all"):
        subset = [i for i in slots if name == "all" or paired["065",i]["group"] == name]
        models = {}
        for m in MODELS:
            selected = [paired[m,i] for i in subset]
            taught = [r for r in selected if r["group"] == "taught"]
            models[m] = {
                "passed": sum(flag(r["passed"]) for r in selected),
                "original_cases_passed": sum(int(r["original_cases_passed"]) for r in selected),
                "additional_cases_passed": sum(int(r["additional_cases_passed"]) for r in selected),
                "taught_code_exact": sum(flag(r["exact_demonstration_code"]) for r in taught),
                "taught_tokens_exact": sum(flag(r["exact_demonstration_tokens"]) for r in taught),
                "at_output_limit": sum(flag(r["hit_limit"]) for r in selected),
            }
        changes = {}
        for control in ("065", "085"):
            states = [(flag(paired[control,i]["passed"]),flag(paired["088",i]["passed"])) for i in subset]
            changes["088_vs_"+control] = {
                "gains": states.count((False,True)), "regressions": states.count((True,False)),
                "both_pass": states.count((True,True)), "both_fail": states.count((False,False)),
            }
        groups[name] = {"tasks":len(subset), "models":models, "paired":changes}
    assert [groups[g]["models"]["065"]["passed"] for g in GROUPS] == [0,5,0]
    return groups


def validate():
    for path in ROOT.glob("results/*/training-programs.csv"):
        summary = json.loads((path.parent/"summary.json").read_bytes())
        assert summary["groups"] == summarize(path)
        assert summary["new_model_calls"] == 26 and summary["restored_answers"] == 16
        assert summary["new_native_replays"] == 52 and summary["total_programs"] == 42
        assert summary["case_entries_per_model"] == 14 * 34
        assert summary["optimizer_updates"] == summary["official_final_accesses"] == 0
        assert set(summary["hardware"]) == {"085","088"}
        assert all(h["samples"] > 0 and h["gpu_worker_seconds"] > 0 for h in summary["hardware"].values())
        assert abs(summary["total_gpu_worker_seconds"] - sum(h["gpu_worker_seconds"] for h in summary["hardware"].values())) < 1e-5


if __name__ == "__main__":
    validate()
