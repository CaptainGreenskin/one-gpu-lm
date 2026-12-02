"""Measure output length and matched regressions for the two languages whose prompt changed."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def summarize(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    affected = [row for row in rows if row["origin"] == "new"]
    pairs = {(r["model"], r["suite"], r["slot"]) for r in affected}
    if len(pairs) != len(affected) or len(pairs) != 68:
        raise ValueError("Expected one affected program per checkpoint on all 34 tasks")
    counts = Counter((r["model"], r["language"]) for r in affected)
    if counts != {(m, lang): 17 for m in ("base", "088") for lang in ("python", "javascript")}:
        raise ValueError("Expected 17 Python and 17 JavaScript programs for each checkpoint")
    summary = []
    for model in ("base", "088"):
        for language in ("python", "javascript"):
            subset = [r for r in affected if r["model"] == model and r["language"] == language]
            current = [int(r["output_tokens"]) for r in subset]
            original = [int(r["old_output_tokens"]) for r in subset]
            limits = [r["hit_generation_limit"] == "True" for r in subset]
            if any(r["hit_generation_limit"] not in ("True", "False") for r in subset):
                raise ValueError("Missing actual stopping reason")
            if any(not 0 <= n <= 512 for n in current + original) or any(limit and n != 512 for limit, n in zip(limits, current)):
                raise ValueError("Output length and physical stopping flag disagree")
            losses = [r["old_protocol_passed"] == "True" and
                      (r["passed"] != "True" or r["replay_agrees"] != "True") for r in subset]
            summary.append({
                "model": model, "language": language, "tasks": len(subset),
                "original_output_tokens": sum(original), "new_output_tokens": sum(current),
                "original_outputs_at_512": original.count(512), "new_outputs_at_512": current.count(512),
                "new_reported_truncations": sum(limits), "new_regressions": sum(losses),
                "new_regressions_truncated": sum(lost and lim for lost, lim in zip(losses, limits)),
            })
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paired_scores", type=Path)
    args = cli.parse_args()
    print(json.dumps(summarize(args.paired_scores), indent=2))
