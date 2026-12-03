"""Check the frozen specialist comparison and any subsequently published task pairs."""
from collections import Counter
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def summarize(rows):
    if len(rows) != 8 or len({r["task"] for r in rows}) != 8 or sorted(Counter(r["family"] for r in rows).values()) != [2] * 4:
        raise ValueError("Expected all eight distinct task pairs across the four registered families")
    for row in rows:
        if row["base"] not in ("True", "False") or row["065"] not in ("True", "False") or row["audit"] != "True":
            raise ValueError("Require two audited decisions for each task")
    if Counter(r["language"] for r in rows) != {"python": 4, "javascript": 4}:
        raise ValueError("Both registered language cohorts must be complete")
    wins = [r for r in rows if r["base"] == "False" and r["065"] == "True"]
    losses = [r for r in rows if r["base"] == "True" and r["065"] == "False"]
    return {"base_passed": sum(r["base"] == "True" for r in rows), "candidate_passed": sum(r["065"] == "True" for r in rows),
            "candidate_only": len(wins), "base_only": len(losses), "both_failed": sum(r["base"] == r["065"] == "False" for r in rows),
            "both_passed": sum(r["base"] == r["065"] == "True" for r in rows),
            "families_with_gain": len({r["family"] for r in wins}),
            "pilot_supported": len(wins) >= 2 and not losses and len({r["family"] for r in wins}) >= 2}


if __name__ == "__main__":
    protocol = json.loads((ROOT / "protocol.json").read_bytes())
    assert protocol["arms"] == ["base", "065"] and protocol["tasks"] == 8 and protocol["repetitions"] == 1
    assert protocol["max_total_generated_tokens"] == protocol["max_model_calls"] * protocol["max_generated_tokens_per_call"] == 6144
    assert protocol["formal_final_accesses"] == 0 and protocol["training_updates"] == 0
    for p in ROOT.glob("results/*/pairs.csv"):
        with p.open(newline="") as stream:
            counts = summarize(list(csv.DictReader(stream)))
        assert counts == json.loads((p.parent / "summary.json").read_bytes())["outcomes"]
    print("Verified the repository repair replication protocol and available paired evidence.")
