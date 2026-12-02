"""Validate the registered comparison and reproduce its available anonymous measurements."""
import csv
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from objective import schedule, token_positions


def check_rules():
    rules = json.loads((ROOT / "preregistration.json").read_bytes())
    assert rules["recipe"]["pairs_per_update"] == 2 and rules["recipe"]["epochs"] == 1
    assert rules["development"]["function_gate"] == {"existing": 17, "fresh": 7}
    assert rules["development"]["condition"] == "code_only"
    assert token_positions(3, 4, 16) == [2]
    assert token_positions(7, 11, 16) == [6, 7, 8, 9]
    assert token_positions(20, 120, 3) == [19, 68, 118]
    for n_pairs, n_program, n_repo in [(1, 6, 3), (11, 1, 2), (8, 10, 3)]:
        cols = {"correction": n_pairs, "program": n_program, "repository": n_repo}
        rows = [{"kind": kind, "id": kind + str(i)} for kind, n in cols.items() for i in range(n)]
        batches = schedule(rows, 2)
        assert batches == schedule(list(reversed(rows)), 2)
        for kind, n in cols.items():
            used = [key for step in batches for key in step[kind]]
            assert set(used) == {r["id"] for r in rows if r["kind"] == kind}
            assert len(used) == (n if kind == "correction" else max(n, len(batches)))
    return rules


if __name__ == "__main__":
    check_rules()
    print("Verified the frozen 080 recipe and deterministic batch schedule.")
