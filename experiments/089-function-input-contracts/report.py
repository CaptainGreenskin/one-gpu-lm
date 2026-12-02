"""Recompute whole-task scores and paired changes across the three request conditions."""
from collections import Counter
import csv
import json
from pathlib import Path
import runpy


ROOT = Path(__file__).resolve().parent
ARMS = ("original", "general", "declared")
SIZES = {"taught":6,"prior_success":5,"remaining_error":3}


def summarize(file):
    with file.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    trials = {(int(r["slot"]),r["arm"]):r for r in rows}
    slots = sorted({i for i,a in trials})
    assert len(slots)==14 and len(rows)==len(trials)==42 and set(trials)=={(i,a) for i in slots for a in ARMS}
    assert Counter(trials[i,"original"]["group"] for i in slots)==SIZES
    for i in slots:
        assert len({(trials[i,a]["group"],trials[i,a]["language"]) for a in ARMS})==1
        for a in ARMS:
            row=trials[i,a]
            n,m=int(row["original_cases_passed"]),int(row["additional_cases_passed"])
            assert 0<=n<=10 and 0<=m<=24 and row["passed"] in ("True","False")
            assert (row["passed"]=="True")==(n==10 and m==24) and 0<=int(row["output_tokens"])<=512
        assert int(trials[i,"original"]["input_tokens"]) < int(trials[i,"general"]["input_tokens"]) < int(trials[i,"declared"]["input_tokens"]) <= 8192
    scores={}
    for g in (*SIZES,"all"):
        cohort=[i for i in slots if g=="all" or trials[i,"original"]["group"]==g]
        arms={}
        for a in ARMS:
            selected=[trials[i,a] for i in cohort]
            arms[a]={"passed":sum(r["passed"]=="True" for r in selected),
                     "case_passes":sum(int(r["original_cases_passed"])+int(r["additional_cases_passed"]) for r in selected)}
        paired={}
        for before,after in (("original","general"),("original","declared"),("general","declared")):
            states=[(trials[i,before]["passed"]=="True",trials[i,after]["passed"]=="True") for i in cohort]
            paired[after+"_vs_"+before]={"gains":states.count((False,True)),"regressions":states.count((True,False))}
        scores[g]={"tasks":len(cohort),"arms":arms,"paired":paired}
    assert [scores[g]["arms"]["original"]["passed"] for g in SIZES]==[0,5,0]
    return scores


def validate():
    design=json.loads((ROOT/"design.json").read_bytes())
    assert design["original_answers"]==14 and design["new_model_calls"]==28
    assert design["cohorts"]["paired"]["requests"]=={"088":28}
    assert design["optimizer_updates"]==design["official_final_accesses"]==0
    if (ROOT/"list-input-design.json").is_file():
        runpy.run_path(str(ROOT/"list_report.py"))["validate"]()
    for table in ROOT.glob("results/*/programs.csv"):
        result=json.loads((table.parent/"summary.json").read_bytes())
        assert summarize(table)==result["groups"] and result["new_native_replays"]==56
        assert result["new_model_calls"]==28 and result["restored_answers"]==14
        assert result["official_final_accesses"]==result["optimizer_updates"]==0
        with table.open(newline="") as stream:
            trials={(r["slot"],r["arm"]):r for r in csv.DictReader(stream)}
        counts=Counter()
        for slot,arm in trials:
            base=trials[slot,arm]
            if arm!="original" or base["passed"]=="True" or base["hit_limit"]=="True":
                continue
            for extra in ("general","declared"):
                r=trials[slot,extra]
                if r["passed"]=="True" and r["hit_limit"]=="False":
                    counts[extra]+=1
                    break
        examples=result["verified_training_examples"]
        assert counts==examples["by_teacher_condition"] and sum(counts.values())==examples["training_pairs"]
        assert examples["optimizer_updates"]==examples["official_final_accesses"]==0


if __name__=="__main__":
    validate()
    print("Verified the registered input-contract comparison and available paired results.")
