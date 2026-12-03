"""Count distinct repository tasks at one, two, and three successful repetitions."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

ARMS = ("base", "candidate")


def summarize(path):
    pairs = defaultdict(dict)
    with Path(path).open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = row["family"], int(row["task_number"]), row["multifile"] == "True"
            arm = row["arm"], int(row["repetition"])
            if (row["audit_passed"] != "True" or arm in pairs[key] or row["multifile"] not in ("True", "False")
                    or row["completed_repair"] not in ("True", "False")):
                raise ValueError("The original table must contain one audited score per task, repetition and arm")
            pairs[key][arm] = row["completed_repair"] == "True"
    expected = {(a, n) for a in ARMS for n in range(3)}
    if (len(pairs) != 60 or len({(f, t) for f, t, multi in pairs}) != 60
            or Counter(k[-1] for k in pairs) != {False: 44, True: 16} or any(set(r) != expected for r in pairs.values())):
        raise ValueError("Expected all three paired repetitions per task on the original 60-task development panel")
    result = {}
    for multifile, label in ((False, "single_file"), (True, "multifile")):
        counts = [(f, sum(row["base", i] for i in range(3)), sum(row["candidate", i] for i in range(3)))
                  for (f, t, multi), row in sorted(pairs.items()) if multi == multifile]
        by_rule = {}
        for n in (1, 2, 3):
            states = [(a >= n, b >= n) for f, a, b in counts]
            by_rule[str(n)] = {"base": sum(a for a, b in states), "candidate": sum(b for a, b in states),
                               "candidate_only": states.count((False, True)), "base_only": states.count((True, False))}
        result[label] = {"distinct_tasks": len(counts), "repetitions_per_task": 3, "at_least_n_repetitions_passed": by_rule,
                         "by_family": {f: {"tasks": sum(g == f for g, a, b in counts),
                                            "base_runs_passed": sum(a for g, a, b in counts if g == f),
                                            "candidate_runs_passed": sum(b for g, a, b in counts if g == f)}
                                       for f in sorted({g for g, a, b in counts})}}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=Path(__file__).parent / "results/2026-12-01-development/matched-repeats.csv")
    print(json.dumps(summarize(parser.parse_args().csv), sort_keys=True, indent=2))
