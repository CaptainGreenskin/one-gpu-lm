"""Recompute public measurements from anonymous rows. Use --plot to regenerate the figures."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from math import isfinite
from pathlib import Path
from statistics import mean


LANGUAGES = ("python","javascript","cpp")
MODELS = ("base","065","066")
SUITES = {"initial":6,"composed":12,"independent":9}


def interface_group(cases):
    if not cases:
        raise ValueError("Expected executed function assertions")
    vector=all(isinstance(c["input"],list) and all(type(x) is int for x in c["input"]) for c in cases)
    integer=all(type(c["expected"]) is int for c in cases)
    return "integer_vector_to_integer" if vector and integer else "other_input_or_output_shape"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read_rows(folder, name):
    with (folder/name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def verify_parent(folder):
    rows=read_rows(folder,"sample.csv")
    check([int(r["slot"]) for r in rows]==list(range(1,37))
          and Counter(r["language"] for r in rows)==dict.fromkeys(LANGUAGES,12), "Incomplete parent sample")
    groups={language:Counter() for language in LANGUAGES}
    for r in rows:
        passed,n=int(r["passed_assertions"]),int(r["assertions"])
        tokens,cap,eligible=map(int,(r["output_tokens"],r["hit_limit"],r["eligible"]))
        check(n==20 and 0<=passed<=n and 0<=tokens<=512 and cap in (0,1) and eligible in (0,1)
              and (not cap or tokens==512) and (passed==n)==(r["reason"]=="ok")
              and (not eligible or 0<passed<n and not cap and tokens<512 and r["reason"]=="wrong_answer"),"Invalid native result")
        group=groups[r["language"]]
        group["passed_all"]+=passed==n
        group["eligible_partial_error"]+=eligible
        group["capped_failure"]+=bool(cap) and passed<n
        group["other_failure"]+=passed<n and not cap and not eligible
        group["hit_limit"]+=cap
    total=sum(groups.values(),Counter())
    return {"collection_prompts":len(rows),"independent_specifications":12,"native_assertions":sum(int(r["assertions"]) for r in rows),
            "by_language":{k:dict(v) for k,v in groups.items()},"total":dict(total)}


def verify_training(folder):
    rows=read_rows(folder,"training.csv")
    check(len(rows)==48 and [int(r["record"]) for r in rows]==list(range(1,49)),"Missing training records")
    parts=[]
    for i in range(12):
        group=rows[4*i:4*i+4]
        values=[float(r["loss"]) for r in group]
        check([int(r["update"]) for r in group]==[i+1]*4 and all(isfinite(v) and v>=0 for v in values)
              and all(0<int(r["supervised_tokens"])<int(r["tokens"]) for r in group)
              and [r["record_group_kind"]=="standalone_function_code" for r in group]==[True,True,True,False],
              "Training update does not match its preregistration")
        parts.append(mean(values))
    return {"optimizer_updates":12,"records":48,"input_tokens":sum(int(r["tokens"]) for r in rows),
            "supervised_tokens":sum(int(r["supervised_tokens"]) for r in rows),"mean_record_loss_by_update":parts}


def verify_development(folder):
    rows=read_rows(folder,"matched-functions.csv")
    required={(s,m,i) for s,n in SUITES.items() for m in MODELS for i in range(1,n+1)}
    data={(r["suite"],r["model"],int(r["slot"])):r for r in rows}
    check(set(data)==required and len(data)==len(rows),"Missing or duplicate development arm")
    groups={}
    for suite,n in SUITES.items():
        group={m:{"passed":0,"hit_limit":0} for m in MODELS}
        pairs={m:{"gains":0,"losses":0} for m in MODELS[:-1]}
        for i in range(1,n+1):
            counter={m:data[suite,m,i] for m in MODELS}
            languages={r["language"] for r in counter.values()}
            check(len(languages)==1 and languages<=set(LANGUAGES),"Incompatible paired language")
            for m,r in counter.items():
                success,tokens=int(r["passed"]),int(r["output_tokens"])
                check(success in (0,1) and 0<=tokens<=512,"Invalid development score")
                group[m]["passed"]+=success
                group[m]["hit_limit"]+=tokens==512
            for m,pair in pairs.items():
                earlier,later=int(counter[m]["passed"]),int(counter["066"]["passed"])
                pair["gains"]+=later>earlier
                pair["losses"]+=later<earlier
        groups[suite]={"tasks":n,"models":group,"paired_066_against":pairs}
    secondary=json.loads((Path(__file__).parent/"development-interface-groups.json").read_bytes())
    assignments=secondary["anonymous_slots"]
    expected={(s,i) for s,n in SUITES.items() for i in range(1,n+1)}
    check(len(assignments)==len(expected) and {(r["suite"],r["slot"]) for r in assignments}==expected,
          "The interface groups must partition all development tasks")
    interfaces={}
    for label in ("integer_vector_to_integer","other_input_or_output_shape"):
        slots=[(r["suite"],r["slot"]) for r in assignments if r["group"]==label]
        check(len(slots)==secondary["counts"][label],"Interface assignment differs from the preregistration")
        score={m:[int(data[s,m,i]["passed"]) for s,i in slots] for m in MODELS}
        prior,new=score["065"],score["066"]
        interfaces[label]={"tasks":len(slots),"passed":{m:sum(v) for m,v in score.items()},
                           "gains_vs_065":sum(b>a for a,b in zip(prior,new)),"losses_vs_065":sum(b<a for a,b in zip(prior,new))}
    return {"tasks":sum(SUITES.values()),"model_generations_066":sum(SUITES.values()),"suites":groups,
            "by_interface":interfaces,
            "total_passed":{m:sum(x["models"][m]["passed"] for x in groups.values()) for m in MODELS}}


def measure(folder):
    available=[(n,fn) for n,fn in (("sample.csv",verify_parent),("training.csv",verify_training),
                                    ("matched-functions.csv",verify_development)) if (folder/n).is_file()]
    check(len(available)==1,"Choose one result directory")
    return available[0][1](folder)


def verify_registration():
    exp=Path(__file__).resolve().parent
    root=exp.parent.parent
    design=json.loads((exp/"training-design.json").read_bytes())
    reg=json.loads((exp/"training-registration.json").read_bytes())
    collection=json.loads((exp/"collection-design.json").read_bytes())
    required={str((exp/n).relative_to(root)) for n in ("train.py","collection-design.json","training-design.json")}
    check(set(reg["source_sha256"])==required and
          all(hashlib.sha256((root/n).read_bytes()).hexdigest()==v for n,v in reg["source_sha256"].items()),
          "Registered source hashes changed")
    check(reg["registered_updates"]==design["training_budget"]["optimizer_updates"]==12 and
          collection["training_functions"]==design["admitted_reference_records"]==36 and
          reg["training_records"]==36+design["repository_replay_records"]==48 and
          collection["input_sha256"]==design["function_sha256"] and collection["native_assertions"]==design["assertions"]==720,
          "Inconsistent sample or training budget")
    return reg


def plot(folder,values):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure,ax=plt.subplots(figsize=(7.4,3.9),layout="constrained")
    try:
        if "collection_prompts" in values:
            start=[0]*3
            for key,label,color in (("passed_all","Passed","#177e72"),("eligible_partial_error","Partial wrong answer","#c77d19"),
                                    ("capped_failure","Capped failure","#8462a5"),("other_failure","Other failure","#7d8588")):
                counts=[values["by_language"][lang][key] for lang in LANGUAGES]
                ax.bar(["Python","JavaScript","C++17"],counts,bottom=start,label=label,color=color)
                start=[a+b for a,b in zip(start,counts)]
            ax.set(ylabel="Training prompts",title="065 answers on original training functions",ylim=(0,15))
            ax.legend(frameon=False,ncols=2,fontsize=8)
        elif "optimizer_updates" in values:
            ax.plot(range(1,13),values["mean_record_loss_by_update"],marker="o",color="#087f75")
            ax.set(xlabel="Optimizer update",ylabel="Mean training loss per record",title="066 fixed-budget continuation",xticks=range(1,13))
        else:
            rows=read_rows(folder,"matched-functions.csv")
            for model,color in zip(MODELS,("#7d8588","#c77d19","#087f75")):
                lengths=sorted(int(r["output_tokens"]) for r in rows if r["model"]==model and int(r["passed"]))
                ax.step([0,*lengths,512],[0,*range(1,len(lengths)+1),len(lengths)],where="post",label=model,color=color,linewidth=2)
            ax.set(xlabel="Actual output length (tokens)",ylabel="Cumulative passed tasks",title="Paired function development, 27 tasks",xlim=(0,512))
            ax.legend(frameon=False)
        ax.spines[["top","right"]].set_visible(False)
        figure.savefig(folder/"curve.png",dpi=155)
    finally:
        plt.close(figure)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder",type=Path,nargs="?")
    parser.add_argument("--plot",action="store_true")
    opt=parser.parse_args()
    registration=verify_registration()
    result_root=Path(__file__).resolve().parent/"results"
    folders=[opt.folder] if opt.folder else sorted({p.parent for p in result_root.glob("*/summary.json")})
    results={}
    for folder in folders:
        measured=measure(folder)
        if (folder/"summary.json").is_file():
            published=json.loads((folder/"summary.json").read_bytes())
            check(published["measurements"]==measured,"Public summary differs from the rows")
        if opt.plot:
            plot(folder,measured)
        results[folder.name]=measured
    print(json.dumps({"training_protocol_sha256":registration["protocol_sha256"],"results":results},indent=2,allow_nan=False))
