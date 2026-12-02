"""Recompute the dosage comparison from published records using Python's standard library."""
import csv
from hashlib import sha256
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def records(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def validate():
    design = read(ROOT / "design.json")
    assert design["epochs"] == 1 and design["updates"] == design["corrections"] == 15
    assert design["total_records"] == 60 and design["parent"] == "065"
    assert design["development"]["function_gate"] == {"existing": 17, "fresh": 7}
    assert design["development"]["calls_per_function"] == 1 and design["development"]["max_output_tokens"] == 512
    for name, expected in design["reused_code_sha256"].items():
        assert sha256((ROOT.parents[1] / name).read_bytes()).hexdigest() == expected
    reg = ROOT / "training-registration.json"
    if reg.exists():
        binding = read(reg)
        assert binding["exact_prefix_records"] == binding["training_records"] == 60
        assert binding["registered_updates"] == 15 and binding["optimizer_updates_at_registration"] == 0
        for label in ("ids", "labels"):
            assert binding[f"source_full_{label}_sha256"] == design["two_pass_run"][f"{label}_sha256"]
    for file in ROOT.glob("results/*/training-evidence.json"):
        m = read(file)["metrics"]
        curve = records(file.parent / "prefix-loss.csv")
        assert len(curve) == m["action_records_consumed"] == 60
        assert m["optimizer_steps"] == 15 and m["saved_reload_greedy_ids_equal"]
        assert [x["mode"] for x in curve] == ["whole", "edit", "retain", "action"] * 15
        assert m["input_tokens"] == sum(int(x["tokens"]) for x in curve) == read(reg)["input_tokens"]
        assert m["supervised_tokens"] == sum(int(x["supervised_tokens"]) for x in curve) == read(reg)["supervised_tokens"]
    for file in ROOT.glob("results/*/paired-scores.csv"):
        rows = records(file)
        scores = read(file.parent / "summary.json")
        assert len({(r["suite"], r["slot"], r["model"]) for r in rows}) == len(rows) == 192
        passed = {g: dict.fromkeys(("base", "065", "086", "085"), 0) for g in ("existing", "fresh", "transfer")}
        for row in rows:
            group = row["suite"] if row["suite"] in ("fresh", "transfer") else "existing"
            passed[group][row["model"]] += row["passed"] == row["native_replay_agrees"] == "True"
        assert passed == scores["passed"]
        assert scores["function_gate_passed"] == (passed["existing"]["086"] >= 17 and passed["fresh"]["086"] >= 7)
        assert scores["new_model_calls"] == 48 and scores["new_native_replays"] == 96
        assert scores["official_final_accesses"] == 0


if __name__ == "__main__":
    validate()
    print("Validated the registered 15-update comparison and all available measurements.")
