"""Generate and score both real checkpoints under the same user-visible function protocol."""
import gzip
import json
import os
from pathlib import Path
from time import sleep

import format_study as original
from contract_wording import prompt
from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import atomic_json, identity_digest, utc
from one_gpu_lm.evaluation.sandbox import Sandbox, extract_code


MODELS = ("base","088")
gen = original.generation


def configure(cfg):
    if cfg["design"]["requests"] != {"base":34,"088":34}:
        raise ValueError("Use both checkpoints on all 34 Python and JavaScript development prompts")
    gen.MODELS = MODELS
    gen.key = lambda model,slot: f"contract090-{model}-{slot:03d}"
    gen.expected_tasks = lambda tasks,model: tasks


def generate(cfg):
    configure(cfg)
    gen.run(cfg)


def panel(cfg):
    if os.environ.get("CUDA_VISIBLE_DEVICES")!="" or os.environ.get("HF_HUB_OFFLINE")!="1":
        raise ValueError("Use the offline CPU evaluator")
    for key,field in (("prompts","inputs_sha256"),("fixtures","fixtures_sha256")):
        if sha256(Path(cfg[key]))!=cfg["design"][field]:
            raise ValueError("The registered development data changed")
    questions,fixtures=(json.loads(gzip.decompress(Path(cfg[k]).read_bytes())) for k in ("prompts","fixtures"))
    if len(fixtures)!=34 or len({(f["suite"],f["fixture_slot"]) for f in fixtures})!=34:
        raise ValueError("Require the complete affected development subset")
    for i,(q,f) in enumerate(zip(questions,fixtures,strict=True),1):
        t=f["task"]
        if (t["split"]!="development" or t["provenance"]["training_allowed"] is not False
                or (q["slot"],q["group"],q["fixture_slot"],q["language"])!=(i,f["suite"],f["fixture_slot"],t["language"])
                or t["language"] not in ("python","javascript")
                or q["prompt"]!=prompt(t["prompt"]+cfg["design"]["code_only_suffix"],"general")):
            raise ValueError("Only append the same field-independent instruction to the original source-only prompt")
    executor=Path(cfg["executor"])
    if sha256(executor)!=cfg["executor_sha256"]:
        raise ValueError("Verify the evaluator definition")
    runtime=gen.read(executor)
    node=Path(runtime["function_node_path"])
    if sha256(node)!=runtime["function_node_sha256"]:
        raise ValueError("Verify the original JavaScript runtime")
    return list(zip(questions,fixtures)),Sandbox(node,process_limit=1024)


def answer(cfg,model,q,f,wait=False):
    run=Path(cfg["run"])
    path=gen.claim_path(run,model,q["slot"])
    while wait and not path.is_file():
        status=run/"status.json"
        if status.exists() and gen.read(status)["phase"] in ("complete","failed"):
            raise RuntimeError("Missing a physical claim when the generator has already finished")
        sleep(3)
    claim=gen.read(path)
    response,journal=gen.response_from(run,claim["directory"],model,q,cfg["design"])
    if (identity_digest(response)!=claim["result_sha256"] or journal["payload_sha256"]!=claim["payload_sha256"]
            or response["input_tokens_sha256"]!=f["prefix_sha256"] or response["input_tokens"]!=f["input_tokens"]):
        raise ValueError("Match the serving result to the independently encoded input")
    return path,claim,response,journal


def grade(cfg):
    configure(cfg)
    cases,sandbox=panel(cfg)
    folder=Path(cfg["grader_directory"])
    archive=folder/"private"
    archive.mkdir(mode=0o700,parents=True,exist_ok=True)
    state={"phase":"grading","started_utc":utc(),"records":[],"dropped":[],"model_generations":0,
           "optimizer_updates":0,"final_test_accesses":0,"design_sha256":cfg["design_sha256"]}
    atomic_json(folder/"status.json",state)
    for model in MODELS:
        for q,f in cases:
            path,claim,y,j=answer(cfg,model,q,f,wait=True)
            source=extract_code(y["text"])
            cache=archive/f'{model}-{q["slot"]:03d}.json'
            if not cache.exists():
                atomic_json(cache,{"claim_sha256":sha256(path),"code_sha256":identity_digest(source),
                                   "first":sandbox.score(f["task"],source),"again":sandbox.score(f["task"],source)})
            native=gen.read(cache)
            if native["claim_sha256"]!=sha256(path) or native["code_sha256"]!=identity_digest(source):
                raise ValueError("Resume the same generated program")
            row=original.receipt(f["task"],f["suite"],f["fixture_slot"],model,"general",y,j,native["first"],"new")
            row.update(native_replay_agrees=native["first"]==native["again"],native_receipt_sha256=sha256(cache))
            state["records"].append(row)
            atomic_json(folder/"status.json",state)
    state.update(phase="complete",finished_utc=utc())
    atomic_json(folder/"status.json",state)


def private_answers(cfg):
    configure(cfg)
    cases,_=panel(cfg)
    folder=Path(cfg["grader_directory"])
    rows=iter(gen.read(folder/"status.json")["records"])
    events=[]
    for model in MODELS:
        for q,f in cases:
            row=next(rows)
            path,claim,y,j=answer(cfg,model,q,f)
            cache=folder/"private"/f'{model}-{q["slot"]:03d}.json'
            n=gen.read(cache)
            if ((row["model"],row["suite"],row["slot"])!=(model,f["suite"],f["fixture_slot"])
                    or row["response_sha256"]!=identity_digest(y) or row["payload_sha256"]!=j["payload_sha256"]
                    or row["native_receipt_sha256"]!=sha256(cache) or n["claim_sha256"]!=sha256(path)
                    or row["code_sha256"]!=n["code_sha256"] or n["code_sha256"]!=identity_digest(extract_code(y["text"]))):
                raise ValueError("Restore each original physical model response and both native grades")
            events.append({"model":model,"request_slot":q["slot"],"claim":claim,"response":y,"native":n,"row":row})
    if next(rows,None) is not None:
        raise ValueError("Unexpected extra verdict")
    return events
