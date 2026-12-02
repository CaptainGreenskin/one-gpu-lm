"""Recompute the development thresholds, paired checkpoint changes and physical call counts."""
from collections import Counter
import csv
import json
from pathlib import Path


ROOT=Path(__file__).resolve().parent
MODELS=("base","088")
GROUPS={"existing":27,"fresh":9,"transfer":12}


def group(suite):
    return suite if suite in ("fresh","transfer") else "existing"


def summarize(path):
    with path.open(newline="") as stream:
        rows=list(csv.DictReader(stream))
    paired={(r["suite"],int(r["slot"]),r["model"]):r for r in rows}
    keys={(s,i) for s,i,m in paired}
    assert len(keys)==48 and len(paired)==len(rows)==96 and set(paired)=={(s,i,m) for s,i in keys for m in MODELS}
    assert Counter(group(s) for s,i in keys)==GROUPS
    assert Counter(r["origin"] for r in rows)=={"new":68,"restored":28}
    for k in keys:
        a,b=(paired[(*k,m)] for m in MODELS)
        assert all(a[v]==b[v] for v in ("language","input_tokens","cases","condition","origin"))
        assert (a["condition"],a["origin"])==(("code_only","restored") if a["language"]=="cpp" else ("general","new"))
    for r in rows:
        assert r["replay_agrees"] in ("True","False") and r["passed"] in ("True","False")
        assert (r["passed"]=="True")==(int(r["passed_cases"])==int(r["cases"]))
        assert 0<int(r["input_tokens"])<=8192 and 0<=int(r["output_tokens"])<=512
    solved=lambda r:r["passed"]==r["replay_agrees"]=="True"
    score,change={},{}
    for g in GROUPS:
        cohort=[k for k in keys if group(k[0])==g]
        score[g]={m:sum(solved(paired[(*k,m)]) for k in cohort) for m in MODELS}
        states=[tuple(solved(paired[(*k,m)]) for m in MODELS) for k in cohort]
        change[g]={"gains":states.count((False,True)),"regressions":states.count((True,False))}
    return score,change


def validate():
    design=json.loads((ROOT/"design.json").read_bytes())
    assert design["cohorts"]["paired"]["requests"]=={"base":34,"088":34}
    assert design["restored_cpp_answers"]==28 and design["new_model_calls"]==68
    assert design["new_optimizer_updates"]==design["official_final_accesses"]==0
    assert design["function_thresholds"]=={"existing":17,"fresh":7}
    for scores in ROOT.glob("results/*/paired-scores.csv"):
        result=json.loads((scores.parent/"summary.json").read_bytes())
        s,c=summarize(scores)
        assert s==result["passed"] and c==result["candidate_vs_same_prompt_base"]
        assert result["function_gate_passed"]==(s["existing"]["088"]>=17 and s["fresh"]["088"]>=7)
        assert result["new_model_calls"]==68 and result["new_native_replays"]==136 and result["official_final_accesses"]==0


if __name__=="__main__":
    validate()
    print("Verified the matched function development experiment and available release thresholds.")
