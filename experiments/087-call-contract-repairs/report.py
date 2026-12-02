import csv
import importlib.util
import json
from pathlib import Path


ROOT=Path(__file__).resolve().parent


def validate():
    spec=importlib.util.spec_from_file_location("call_contract",ROOT/"interface.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    source="def solve(values, limit):\n    return sum(values[:limit])"
    rule,edited=module.adapt("python",["limit","values"],source)
    assert rule=="named_parameters" and "data['values']" in edited
    explicit="def solve(data):\n    return len(data['items'])"
    assert module.adapt("python",["items"],explicit)==("unchanged",explicit)
    js="function solve(data) {\n  return data.items.length;\n}"
    assert module.adapt("javascript",["items"],js)==("unchanged",js)
    unpack="def solve(data):\n    events, gap = data\n    return len(events) + gap"
    assert module.adapt("python",["events","gap"],unpack)[0]=="unpacked_fields"
    js_single="function solve(rows) {\n  return rows.map(x => x.id);\n}"
    assert module.adapt("javascript",["records"],js_single)[0]=="single_field"
    design=json.loads((ROOT/"design.json").read_bytes())
    assert design["population"]==14 and design["model_calls"]==0 and design["replays_per_arm"]==2
    for f in ROOT.glob("results/*/outcomes.csv"):
        with f.open(newline="") as stream: rows=list(csv.DictReader(stream))
        s=json.loads((f.parent/"summary.json").read_bytes())
        assert len(rows)==len({r["slot"] for r in rows})==s["tasks"]==design["population"]
        assert all(r["double_replay_agrees"]==r["reference_passed"]=="True" for r in rows)
        assert s["gains"]==sum(r["adapted_passed"]=="True" and r["original_passed"]=="False" for r in rows)
        assert s["regressions"]==sum(r["adapted_passed"]=="False" and r["original_passed"]=="True" for r in rows)
        for arm in ("original","adapted"):
            assert s[arm+"_passed"]==sum(r[arm+"_passed"]=="True" for r in rows)
            assert s["case_passes_per_arm"][arm]==sum(int(r[arm+"_passed_cases"]) for r in rows)
        for r in rows:
            if r["new_verified_pair"]=="True":
                assert r["changed"]==r["adapted_passed"]==r["fits_training_token_limit"]=="True"
                assert r["original_passed"]=="False" and 0<int(r["candidate_tokens"])<=512
        assert s["new_verified_training_pairs"]==sum(r["new_verified_pair"]=="True" for r in rows)
        assert s["whole_program_replays"]==6*len(rows)
        assert s["individual_case_executions"]==6*sum(int(r["cases"]) for r in rows)
        assert s["new_model_calls"]==s["official_final_accesses"]==0


if __name__=="__main__":
    validate()
    print("Verified the interface transformations and the available paired execution results.")
