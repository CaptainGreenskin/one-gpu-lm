"""Reconstruct the paired effect of the shared instruction on list-input training controls."""
from collections import Counter
import csv
import json
from pathlib import Path


def summarize(filename):
    with filename.open(newline="") as stream:
        rows=list(csv.DictReader(stream))
    trials={(r["slot"],r["arm"]):r for r in rows}
    slots={i for i,a in trials}
    assert len(slots)==15 and len(trials)==len(rows)==30 and set(trials)=={(i,a) for i in slots for a in ("original","general")}
    assert Counter(trials[i,"original"]["language"] for i in slots)=={"python":9,"javascript":6}
    for i in slots:
        old,new=trials[i,"original"],trials[i,"general"]
        assert old["language"]==new["language"] and int(old["input_tokens"]) < int(new["input_tokens"]) <= 8192
    for r in rows:
        n,m=int(r["original_cases_passed"]),int(r["additional_cases_passed"])
        assert 0<=n<=20 and 0<=m<=24 and r["passed"] in ("True","False")
        assert (r["passed"]=="True")==(n==20 and m==24) and 0<=int(r["output_tokens"])<=512
    summary={}
    for lang in ("python","javascript","all"):
        cohort=[i for i in slots if lang=="all" or trials[i,"original"]["language"]==lang]
        states=[(trials[i,"original"]["passed"]=="True",trials[i,"general"]["passed"]=="True") for i in cohort]
        summary[lang]={"tasks":len(cohort),"original":sum(x for x,y in states),"general":sum(y for x,y in states),
                       "gains":states.count((False,True)),"regressions":states.count((True,False))}
    return summary


def validate():
    root=Path(__file__).resolve().parent
    design=json.loads((root/"list-input-design.json").read_bytes())
    assert design["cohorts"]["list"]["requests"]=={"088":30} and design["eligible_list_tasks"]==15
    for path in root.glob("results/*/list-programs.csv"):
        result=json.loads((path.parent/"summary.json").read_bytes())
        assert result["groups"]==summarize(path) and result["new_model_calls"]==30 and result["new_native_replays"]==60
        assert result["optimizer_updates"]==result["official_final_accesses"]==0
        inventory=path.parent/"retention-labels.csv"
        if inventory.exists():
            with path.open(newline="") as stream:
                scores={(r["slot"],r["arm"]):r for r in csv.DictReader(stream)}
            with inventory.open(newline="") as stream:
                labels=list(csv.DictReader(stream))
            regressions={s for s,a in scores if a=="original" and scores[s,a]["passed"]=="True"
                         and scores[s,"general"]["passed"]=="False"}
            assert len(labels)==len(regressions) and {r["slot"] for r in labels}==regressions
            for r in labels:
                original,general=(scores[r["slot"],a] for a in ("original","general"))
                assert r["language"]==original["language"] and 0<int(r["positive_tokens_with_eos"])<=512
                assert int(r["negative_observed_tokens"])==int(general["output_tokens"])
                if general["hit_limit"]=="True":
                    assert r["negative_kind"]=="truncated_prefix" and r["negative_tokens_with_eos"]==""
                else:
                    assert r["negative_kind"]=="complete_generation" and 0<int(r["negative_tokens_with_eos"])<=512


if __name__=="__main__":
    validate()
