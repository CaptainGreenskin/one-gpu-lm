"""Check the frozen request, execute all three examples, and recount the public paired rows."""
import csv
import json
import os
from collections import Counter
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
MODELS = ("base", "065")
SIZES = {"existing": 27, "fresh": 9, "transfer": 12}
SUITES = {"initial": 6, "composed": 12, "independent": 9, "fresh": 9, "transfer": 12}


def group(suite):
    return suite if suite in ("fresh", "transfer") else "existing"


def verify_examples():
    recipe = runpy.run_path(str(ROOT / "example_recipe.py"))
    old = json.loads((ROOT.parent / "078-function-format-transfer/design.json").read_bytes())
    assert recipe["SOURCE_ONLY"] == old["conditions"]["code_only"]
    cases = [([], []), ([17, 4, 17], [1, 1, 0]), ([-4, 17, 17, 0, 17], [0, 1, 0, 0, 1])]
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        for lang, source in recipe["EXAMPLES"].items():
            q = recipe["payload"]("A separate target.\n", lang)
            assert q["messages"][0]["content"].endswith("Target task:\nA separate target.\n" + recipe["SOURCE_ONLY"])
            assert q["messages"][0]["content"].count(source) == 1 and q["max_new_tokens"] == 512
            for mutant in (False, True):
                program = source.replace("== 17", "== 71") if mutant else source
                assert (program != source) == mutant
                if lang == "python":
                    checks = "\n".join(f"assert lamp_trace({{'pulses': {xs!r}}}) == {ys!r}" for xs, ys in cases)
                    command = [sys.executable, "-I", "-c", program + "\n" + checks]
                elif lang == "javascript":
                    checks = "\n".join(f"require('assert').deepStrictEqual(lampTrace({{pulses:{xs}}}), {ys});" for xs, ys in cases)
                    command = ["node", "-e", program + "\n" + checks]
                else:
                    vector = lambda xs: "std::vector<int>{" + ",".join(map(str, xs)) + "}"
                    checks = "\n".join(f"if (lamp_trace({vector(xs)}) != {vector(ys)}) return 1;" for xs, ys in cases)
                    (folder / "main.cpp").write_text(program + "\nint main() {\n" + checks + "\n}\n")
                    subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "main.cpp", "-o", "example"], cwd=folder, check=True)
                    command = [str(folder / "example")]
                result = subprocess.run(command, cwd=folder, capture_output=True, timeout=15)
                assert result.returncode == int(mutant), (lang, mutant, result.returncode, result.stderr[:128])


def summarize(path):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    paired = {(r["suite"], int(r["slot"]), r["model"]): r for r in rows}
    keys = sorted({(s, i) for s, i, m in paired})
    assert len(paired) == len(rows) == 96 and Counter(s for s, i in keys) == SUITES
    assert set(paired) == {(*key, model) for key in keys for model in MODELS}
    for key in keys:
        a, b = [paired[(*key, model)] for model in MODELS]
        assert all(a[field] == b[field] for field in ("cases", "language", "input_tokens", "input_tokens_sha256", "payload_sha256"))
        for r in (a, b):
            assert r["condition"] == "worked_example" and r["origin"] == "new"
            assert all(r[f] in ("True", "False") for f in ("passed", "old_protocol_passed", "replay_agrees"))
            assert (r["passed"] == "True") == (int(r["passed_cases"]) == int(r["cases"]))
            assert 0 < int(r["input_tokens"]) <= 8192 and 0 <= int(r["output_tokens"]) <= 512
    summary = {}
    for name in SIZES:
        members = [k for k in keys if group(k[0]) == name]
        states = {}
        for model in MODELS:
            subset = [paired[(*key, model)] for key in members]
            states[model] = [(r["old_protocol_passed"] == "True", r["passed"] == r["replay_agrees"] == "True") for r in subset]
        original = {m: sum(old for old, new in states[m]) for m in MODELS}
        passed = {m: sum(new for old, new in states[m]) for m in MODELS}
        current = [(a[1], b[1]) for a, b in zip(states["base"], states["065"], strict=True)]
        summary[name] = {"tasks": len(members), "source_only": original, "worked_example": passed,
                         "gains": current.count((False, True)), "regressions": current.count((True, False)),
                         "prompt_changes": {m: {"gains": states[m].count((False, True)),
                                                "regressions": states[m].count((True, False))} for m in MODELS}}
    return summary


def passes(panels):
    return panels["existing"]["worked_example"]["065"] >= 17 and panels["fresh"]["worked_example"]["065"] >= 7


if __name__ == "__main__":
    verify_examples()
    design = json.loads((ROOT / "design.json").read_bytes())
    assert design["cohorts"]["paired"]["requests"] == {"base": 48, "065": 48}
    assert design["function_thresholds"] == {"existing": 17, "fresh": 7}
    assert design["new_model_calls"] == 96 and design["official_final_accesses"] == 0
    for scores in ROOT.glob("results/*/paired-scores.csv"):
        result = json.loads((scores.parent / "summary.json").read_bytes())
        panels = summarize(scores)
        assert panels == result["panels"] and passes(panels) == result["function_gate_passed"]
        assert result["new_model_calls"] == 96 and result["new_native_replays"] == 192
    print("Verified the three executable examples, negative controls, and available paired results.")
