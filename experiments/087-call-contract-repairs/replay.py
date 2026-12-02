"""Execute the original program, the interface edit and the project reference in an offline CPU sandbox."""
import gzip
import json
import os
from pathlib import Path

from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import atomic_json, identity_digest, utc
from one_gpu_lm.evaluation.sandbox import extract_code


def run(cfg):
    from aligned_study import MeasuredSandbox
    from interface import adapt
    from transformers import AutoTokenizer

    if os.environ.get("CUDA_VISIBLE_DEVICES")!="" or os.environ.get("HF_HUB_OFFLINE")!="1":
        raise RuntimeError("Use the offline native CPU runtime")
    os.nice(5)
    path=Path(cfg["fixtures"])
    roster_path = Path(cfg["prompts"])
    if sha256(path)!=cfg["design"]["fixtures_sha256"] or sha256(roster_path)!=cfg["design"]["inputs_sha256"]:
        raise ValueError("The enrolled training programs changed")
    records=json.loads(gzip.decompress(path.read_bytes()))
    roster = json.loads(gzip.decompress(roster_path.read_bytes()))
    if [e["task"]["slot"] for e in records] != [e["slot"] for e in roster]:
        raise ValueError("The order of the training programs changed")
    runtime=json.loads(Path("private/parent-runtime.json").read_bytes())
    tokenizer=AutoTokenizer.from_pretrained(runtime["model"],local_files_only=True,trust_remote_code=False)
    exe=Path(cfg["executor"])
    if sha256(exe)!=cfg["executor_sha256"]:
        raise ValueError("Use the pinned evaluator")
    env=json.loads(exe.read_bytes());node=Path(env["function_node_path"])
    if sha256(node)!=env["function_node_sha256"]:
        raise ValueError("The registered JavaScript runtime changed")
    box=MeasuredSandbox(node,process_limit=1024)
    folder=Path(cfg["grader_directory"])
    folder.mkdir(parents=True,exist_ok=True)
    out=folder/"status.json"
    state={"phase":"checking","started_utc":utc(),"records":[],"dropped":[],"design_sha256":cfg["design_sha256"],
           "model_generations":0,"optimizer_updates":0,"final_test_accesses":0}
    atomic_json(out,state)
    for entry, expected in zip(records, roster, strict=True):
        t=entry["task"]; keys=entry["keys"]; original=extract_code(entry["response"])
        if (t["split"]!="train" or keys!=sorted(keys) or
                identity_digest(original)!=expected["code_sha256"] or
                t["payload_sha256"]!=expected["payload_sha256"] or
                not all(isinstance(c["input"],dict) and sorted(c["input"])==keys for c in t["cases"])):
            raise ValueError("Use only the frozen object-input training cohort")
        rule,adapted=adapt(t["language"],keys,original)
        codes={"original":original,"adapted":adapted,"reference":extract_code(t["target"])}
        outcomes={}
        for arm,code in codes.items():
            observations=[box.replay(t,code),box.replay(t,code)]
            if any(v["execution_errors"].get("signal_or_runner_failure",0) for v in observations):
                raise RuntimeError("A native replay encountered an infrastructure failure")
            outcomes[arm]={"observations":observations,"code_sha256":identity_digest(code)}
        ids=tokenizer.encode(adapted+tokenizer.eos_token,add_special_tokens=False)
        complete=(len(ids)<=512 and ids[-1]==tokenizer.eos_token_id and
                  not set(tokenizer.all_special_ids).intersection(ids[:-1]) and tokenizer.decode(ids,skip_special_tokens=True)==adapted)
        state["records"].append({"slot":t["slot"],"language":t["language"],"rule":rule,"changed":adapted!=original,
                                 "outcomes":outcomes,"candidate_tokens":len(ids),"candidate_ids":ids,
                                 "candidate_token_ids_sha256":identity_digest(ids),
                                 "fits_training_token_limit":complete})
        atomic_json(out,state)
    state.update(phase="complete",finished_utc=utc())
    atomic_json(out,state)
