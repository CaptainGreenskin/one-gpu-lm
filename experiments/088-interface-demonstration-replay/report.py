"""Verify the fixed replacement schedule, consumed token counts and available development results."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def validate():
    d = read(ROOT/"design.json")
    slots = d["changed_replay_positions"]
    assert d["parent"] == "065" and d["updates"] == 30 and d["epochs"] == 2
    assert d["total_records"] == 120 and d["demonstrations"] == 6
    assert len(slots) == len(set(slots)) == 12 and all(i%4 == 3 and 1 <= i <= 120 for i in slots)
    assert sum(i <= 60 for i in slots) == 6
    assert d["development"]["function_gate"] == {"existing": 17, "fresh": 7}
    for p, h in d["reused_code_sha256"].items():
        assert sha256((ROOT.parents[1]/p).read_bytes()).hexdigest() == h
    registration = ROOT/"training-registration.json"
    if registration.exists():
        frozen = read(registration)
        assert frozen["changed_replay_positions"] == slots and frozen["identical_original_records"] == 108
        assert frozen["training_records"] == 120 and frozen["optimizer_updates_at_registration"] == 0
    for path in ROOT.glob("results/*/training-evidence.json"):
        m = read(path)["metrics"]
        log = rows(path.parent/"records.csv")
        assert m["action_records_consumed"] == len(log) == 120 and m["optimizer_steps"] == 30
        assert [i for i,r in enumerate(log,1) if r["target_source"]=="verified_interface_repair"] == slots
        assert m["input_tokens"] == sum(int(r["tokens"]) for r in log) and m["saved_reload_greedy_ids_equal"]
    for path in ROOT.glob("results/*/paired-scores.csv"):
        scores = read(path.parent/"summary.json")
        paired = rows(path)
        assert len({(r["suite"],r["slot"],r["model"]) for r in paired}) == len(paired) == 192
        passed = {g:dict.fromkeys(("base","065","085","088"),0) for g in ("existing","fresh","transfer")}
        for row in paired:
            g = row["suite"] if row["suite"] in ("fresh","transfer") else "existing"
            passed[g][row["model"]] += row["passed"] == row["native_replay_agrees"] == "True"
        assert passed == scores["passed"]
        assert scores["function_gate_passed"] == (passed["existing"]["088"] >= 17 and passed["fresh"]["088"] >= 7)
        assert scores["new_native_replays"] == 96 and scores["official_final_accesses"] == 0
        review = path.parent/"changed-programs.csv"
        if review.is_file():
            arms = {(r["suite"],r["slot"],r["model"]):r for r in paired}
            changed = {(s,i) for s,i,m in arms if m=="088" and arms[s,i,"085"]["passed"] != arms[s,i,m]["passed"]}
            cases = rows(review)
            assert {(r["suite"],r["slot"],r["model"]) for r in cases} == {(s,i,m) for s,i in changed for m in ("085","088")}
            assert len(changed)==4 and len(cases)==8 and sum(int(r["cases"]) for r in cases)*2==76
            for r in cases:
                original = arms[r["suite"],r["slot"],r["model"]]
                reasons = r["case_outcomes"].split()
                assert len(reasons) == int(original["cases"]) == int(r["cases"])
                assert reasons.count("ok") == int(original["passed_cases"]) == int(r["passed_cases"])
                assert r["output_tokens"] == original["output_tokens"]
    if any(ROOT.glob("results/*/training-programs.csv")):
        runpy.run_path(str(ROOT/"fit_scores.py"))["validate"]()


if __name__ == "__main__":
    validate()
    print("Verified the two-pass replacement experiment and its available measurements.")
