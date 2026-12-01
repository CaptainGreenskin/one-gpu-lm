"""Warm-start a single 065 LoRA on three native functions and one audited repository action per step."""

import argparse
from collections import Counter
from hashlib import sha256 as hash_bytes
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

from one_gpu_lm.common.agent_policy import validate_policy
from one_gpu_lm.common.privacy import verify_private_labels
from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import atomic_json, gpu_lock_path, identity_digest, single_writer, utc
from one_gpu_lm.common.telemetry import Telemetry
from one_gpu_lm.common.training_encoding import encode_training_example
from one_gpu_lm.models.adapter_bundle import FILES, verify_adapter
from one_gpu_lm.models.hf_runtime import Runtime
from one_gpu_lm.models.release_lineage import audited_training
from one_gpu_lm.models.verify import verify_model
from one_gpu_lm.training.state import state_digest
from one_gpu_lm.verified.candidate_handoff import TRAINING_RECEIPTS, ordinary_files
from one_gpu_lm.verified.continuation_training import unchanged
from one_gpu_lm.verified.runtime_identity import verify as verify_environment


NAME = "066-multilingual-function-practice"
EXP = Path("experiments") / NAME
JOB = Path("private") / NAME
RUN = Path("runs/q066-function-practice")
PARENT = Path("private/065-observed-function-dpo/protocol.json")
REPLAY = Path("private/062-semantic-repair-sft/protocol.json")
DATA, SOURCES = JOB/"training.json", JOB/"sources.json"
PROTOCOL, BUNDLE = JOB/"protocol.json", JOB/"intake.json"
PROJECT = "CaptainGreenskin/one-gpu-lm"
LANGUAGES = ("python","javascript","cpp")


def read(path):
    return json.loads(path.read_bytes())


def check(ok, message):
    if not ok:
        raise ValueError(message)


def preserve(path, value):
    if not path.exists():
        atomic_json(path, value)
    check(read(path) == value, "Registered input changed: " + path.name)


def key_order(value):
    return hash_bytes(("one-gpu-lm/066/v1/" + value).encode()).digest()


def mix(functions, repository):
    families = sorted({row["family"] for row in functions},key=key_order)
    size = len(families)
    indexed = {(row["family"],row["language"]):row for row in functions}
    check(size==12 and len(indexed)==len(functions)==3*size, "Require twelve complete language triplets")
    eligible = [r for r in repository if r["record_group_kind"]!="standalone_function_code"]
    check(all(r["provenance"]["split"]=="train" and r["provenance"]["executed"] for r in eligible),
          "Repository replay requires executed training-only actions")
    kinds = sorted({r["record_group_kind"] for r in eligible})
    by_kind = {k:sorted((r for r in eligible if r["record_group_kind"]==k),key=lambda r:key_order(r["id"])) for k in kinds}
    used = set()
    result = []
    for step in range(size):
        batch = [indexed[families[(step+4*i)%size],language] for i,language in enumerate(LANGUAGES)]
        action = next(r for r in by_kind[kinds[step%len(kinds)]] if r["episode_id"] not in used)
        used.add(action["episode_id"])
        result.extend([*batch,action])
    check(len(result)==len({r["id"] for r in result})==4*size, "Require a complete unique schedule")
    return result


def freeze(root):
    design, batch = read(root/EXP/"training-design.json"), read(root/BUNDLE)
    parent, replay = read(root/PARENT), read(root/REPLAY)
    check(sha256(root/PARENT)==design["parent_protocol_sha256"] and sha256(root/REPLAY)==design["replay_protocol_sha256"]
          and unchanged(root,parent["frozen_files"]) and sha256(root/BUNDLE)==design["intake_sha256"],
          "Verify frozen parent and authorized intake")
    parent_dir = Path(parent["run_directory"])
    review_path, integrity_path = parent_dir/"candidate-input-review.json",parent_dir/"integrity.json"
    evidence = audited_training(root/review_path,root/PARENT,root/parent["profile_path"],root/integrity_path)
    adapter = parent_dir/"private/adapter"
    check(evidence.lineage["integrity_sha256"]==design["parent_integrity_sha256"]
          and all(evidence.integrity["adapter_files_sha256"][name]==sha256(root/adapter/name)==value
                  for name,value in design["parent_adapter_sha256"].items()), "Warm start must be the restored 065")
    local_checks = batch["cpu_admission"]
    functions = batch["functions"]
    admissible_bytes = json.dumps(functions,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()
    check(hash_bytes(admissible_bytes).hexdigest()==local_checks["inputs_sha256"]==design["function_sha256"]
          and local_checks["phase"]=="cpu_admitted_training_functions" and local_checks["verified_records"]==len(functions)
          and local_checks["native_assertions"]==design["assertions"]
          and local_checks["final_test_accesses"]==local_checks["optimizer_updates"]==local_checks["model_generations"]==0,
          "Require all original native references before encoding")
    admitted = {r["id"]:r for r in local_checks["records"]}
    prepared = []
    check(sha256(root/"LICENSE")==design["original_license_sha256"] and PROJECT in evidence.review["sources"],
          "Bind the original project source notice")
    for r in functions:
        receipt = admitted[r["id"]]
        check(r["split"]==r["provenance"]["split"]=="train" and r["provenance"]["repository"]==PROJECT
              and r["provenance"]["license"]=="MIT" and r["provenance"]["source_uses_development_fixture"] is False
              and r["provenance"]["training_allowed"] and receipt["language"]==r["language"]
              and receipt["cases"]==len(r["cases"])==20, "Unaudited original function")
        prepared.append({"id":r["id"],"episode_id":r["id"],"record_group_kind":"standalone_function_code",
                         "messages":[{"role":"user","content":r["prompt"]}],"target":r["target"],
                         "family":r["family"],"language":r["language"],"provenance":dict(r["provenance"],executed=True)})
    old_data, old_schedule = Path(replay["data_path"]), Path(replay["schedule_path"])
    check(all(sha256(root/p)==replay["frozen_files"][str(p)] for p in (old_data,old_schedule)), "Replay changed")
    old_rows = [json.loads(line) for line in (root/old_data).read_bytes().splitlines()]
    rows = mix(prepared,old_rows)
    check(not any(verify_private_labels(rows,(str(root),)).values()), "Private infrastructure in training input")
    sources = {"inherited_065_review_sha256":sha256(root/review_path), "original_license_sha256":design["original_license_sha256"],
               "new_source":"MIT original training exercises", "replay_protocol_sha256":sha256(root/REPLAY),
               "source_counts":dict(Counter(r["provenance"]["repository"] for r in rows)),
               "function_admission":identity_digest(local_checks),"order_sha256":identity_digest([r["id"] for r in rows])}
    check(set(sources["source_counts"])<=set(evidence.review["sources"]), "Unreviewed training source")
    with single_writer(root/JOB/"intake.lock"):
        preserve(root/DATA,rows)
        preserve(root/SOURCES,sources)
        paths = (EXP/"train.py",EXP/"training-design.json",BUNDLE,PARENT,REPLAY,DATA,SOURCES,old_data,old_schedule,
                 integrity_path,review_path,*(adapter/name for name in FILES))
        plan = {k:parent[k] for k in ("model_id","revision","runtime_path","profile_path","model_manifest_path",
                                     "environment_path","expected_trainable_parameters")}
        plan.update(candidate=NAME,kind="native_function_sft_replay",schema_version=1,run_directory=str(RUN),
                    data_path=str(DATA),sources_path=str(SOURCES),adapter_path=str(adapter),parent_review_path=str(review_path),
                    recipe=design["recipe"],expected_records=len(rows),optimizer_updates=len(rows)//4,
                    order_sha256=sources["order_sha256"],frozen_files={**parent["frozen_files"],
                        **{str(p):sha256(root/p) for p in paths}},final_test_opened=False,weights_public=False)
        _,_,encoded = materialize(root,plan,rows)
        preserve(root/PROTOCOL,plan)
    return {"protocol_sha256":sha256(root/PROTOCOL),"design_sha256":sha256(root/EXP/"training-design.json"),
            "training_records":len(rows),"input_tokens":sum(len(e["ids"]) for e in encoded),
            "supervised_tokens":sum(e["supervised_tokens"] for e in encoded),"registered_updates":plan["optimizer_updates"]}


def materialize(root,plan,rows):
    from transformers import AutoTokenizer

    runtime,profile = read(root/plan["runtime_path"]),read(root/plan["profile_path"])
    tokenizer = AutoTokenizer.from_pretrained(runtime["model"],local_files_only=True,trust_remote_code=False)
    native = dict(profile,training=dict(profile["training"],dialogue_format=validate_policy()["format"]))
    original = {r["id"]:r for r in read(root/BUNDLE)["cpu_admission"]["records"]}
    replay = read(root/REPLAY)
    prior = {r["id"]:r for step in read(root/replay["schedule_path"]) for r in step}
    encoded = []
    for row in rows:
        function = row["record_group_kind"]=="standalone_function_code"
        e = encode_training_example(row,tokenizer,native if function else profile)
        n = e["prefix_tokens"]
        check(0<n<len(e["ids"])<=profile["training"]["max_sequence_length"]
              and e["labels"]==[-100]*n+e["ids"][n:], "Unexpected training span")
        if function:
            proof = original[row["id"]]
            check(identity_digest(e["ids"])==proof["reference_sha256"]
                  and identity_digest(e["ids"][:n])==proof["input_tokens_sha256"]
                  and e["supervised_tokens"]==proof["reference_tokens"]<=512, "Reference encoding changed")
        else:
            proof = prior[row["id"]]
            check(identity_digest(e["labels"])==proof["labels_sha256"] and len(e["ids"])==proof["tokens"]
                  and e["supervised_tokens"]==proof["supervised_tokens"], "Replay labels changed")
        encoded.append(e)
    return runtime,profile,encoded


def train(root, plan, rows, runtime_info, profile, encoded):
    import torch
    from peft import PeftModel, get_peft_model_state_dict

    out = root/RUN
    recipe = plan["recipe"]
    with single_writer(gpu_lock_path()):
        active = subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader,nounits"],text=True,timeout=10)
        check(not active.strip() and not out.exists(), "Require an idle card and a fresh registered run")
        (out/"private").mkdir(mode=0o700,parents=True)
        state = {"stage":"loading","complete":False,"started_epoch":time.time(),"started_utc":utc(),
                 "protocol_sha256":sha256(root/PROTOCOL),"profile_sha256":sha256(root/plan["profile_path"]),
                 "data_sha256":sha256(root/DATA),"optimizer_steps":0,"action_records_consumed":0,
                 "development_scores":0,"final_test_opened":False,"weights_public":False}
        curve,updates = [],[]
        atomic_json(out/"result.json",state)
        telemetry = Telemetry(out/"telemetry.csv",1)
        telemetry.start()
        try:
            atomic_json(out/"environment.json",verify_environment(read(root/plan["environment_path"])))
            model_path = Path(runtime_info["model"])
            atomic_json(out/"model-verification.json",verify_model(model_path,root/plan["model_manifest_path"],profile))
            torch.manual_seed(recipe["seed"])
            runtime = Runtime(model_path,profile,out)
            model = PeftModel.from_pretrained(runtime.model,root/plan["adapter_path"],is_trainable=True)
            params = [(n,p) for n,p in model.named_parameters() if p.requires_grad]
            active_params = [p for _,p in params]
            count = sum(p.numel() for p in active_params)
            check(count==plan["expected_trainable_parameters"] and all(".lora_A." in n or ".lora_B." in n for n,_ in params),
                  "Only the inherited LoRA may train")
            initial = state_digest(get_peft_model_state_dict(model))
            frozen = [(p,p.detach().reshape(-1)[:8].clone()) for p in model.parameters() if not p.requires_grad][:3]
            model.enable_input_require_grads()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
            model.train()
            optimizer = torch.optim.AdamW(active_params,lr=recipe["learning_rate"],weight_decay=0.0,foreach=False)
            torch.cuda.reset_peak_memory_stats()
            state.update(stage="training",trainable_parameters=count)
            atomic_json(out/"selection.json",{"order_sha256":plan["order_sha256"],"records":len(rows)})
            started = time.monotonic()
            width = recipe["records_per_update"]
            for first in range(0,len(rows),width):
                tick = time.monotonic()
                optimizer.zero_grad(set_to_none=True)
                for i in range(first,first+width):
                    check(time.time()-state["started_epoch"] < recipe["maximum_pipeline_seconds"], "Training window expired")
                    micro = time.monotonic()
                    e = encoded[i]
                    ids = torch.tensor([e["ids"]],device="cuda")
                    labels = torch.tensor([e["labels"]],device="cuda")
                    obj = model(input_ids=ids,attention_mask=torch.ones_like(ids),labels=labels,use_cache=False)
                    loss = obj.loss
                    check(bool(torch.isfinite(loss)), "Nonfinite training loss")
                    (loss/width).backward()
                    torch.cuda.synchronize()
                    curve.append({"record":i+1,"update":len(updates)+1,"record_group_kind":rows[i]["record_group_kind"],
                                  "tokens":len(e["ids"]),"supervised_tokens":e["supervised_tokens"],"loss":float(loss.detach()),
                                  "seconds":time.monotonic()-micro})
                    del obj, loss, ids, labels
                norm=torch.nn.utils.clip_grad_norm_(active_params,recipe["max_grad_norm"],error_if_nonfinite=True)
                optimizer.step()
                torch.cuda.synchronize()
                updates.append({"step":len(updates)+1,"records":width,"learning_rate":recipe["learning_rate"],
                                "grad_norm":float(norm),"seconds":time.monotonic()-tick})
                state.update(optimizer_steps=len(updates),action_records_consumed=len(curve))
                for name,val in (("curve.json",curve),("updates.json",updates),("result.json",state)):
                    atomic_json(out/name,val)
            state.update(training_seconds=time.monotonic()-started,input_tokens=sum(r["tokens"] for r in curve),
                         supervised_tokens=sum(r["supervised_tokens"] for r in curve),
                         peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                         all_selected_records_consumed=len(rows)==len(curve)==plan["expected_records"],
                         frozen_sample_unchanged=all(torch.equal(p.detach().reshape(-1)[:8],v) for p,v in frozen),
                         frozen_gradients_absent=all(p.grad is None for p in model.parameters() if not p.requires_grad),
                         adapter_changed=state_digest(get_peft_model_state_dict(model))!=initial)
            check(all(state[k] for k in ("frozen_sample_unchanged","frozen_gradients_absent","adapter_changed",
                                         "all_selected_records_consumed")), "Incomplete warm start or frozen gradient violation")
            del optimizer
            for p in active_params:
                p.grad = None
            model.gradient_checkpointing_disable()
            model.peft_config["default"].base_model_name_or_path=profile["model_id"]
            model.peft_config["default"].revision=profile["revision"]
            with TemporaryDirectory(dir=out/"private") as tmp:
                target=Path(tmp)/"adapter"
                model.save_pretrained(target,safe_serialization=True)
                files=ordinary_files(target)
                verify_adapter(target,profile,{n:files[n] for n in FILES})
                probe={"messages":rows[0]["messages"],"max_new_tokens":16}
                runtime.model=model.eval()
                before=runtime.generate(probe)["ids"]
                runtime.model=PeftModel.from_pretrained(model.unload(),target,is_trainable=False).eval()
                after=runtime.generate(probe)["ids"]
                check(before and before==after, "Saved adapter changed the greedy reload probe")
                target.rename(out/"private/adapter")
            atomic_json(out/"adapter.json",{"files":files,"final_test_opened":False,"weights_public":False})
            state.update(saved_reload_greedy_ids_equal=True,reload_probe_ids_sha256=identity_digest(after),stage="completed",complete=True)
        except BaseException as error:
            state.update(stage="failed",error_type=type(error).__name__,complete=False)
            raise
        finally:
            state.update(finished_epoch=time.time(),finished_utc=utc(),telemetry=telemetry.stop(),
                         frozen_files_unchanged=unchanged(root,plan["frozen_files"]))
            if not state["frozen_files_unchanged"]:
                state.update(complete=False,stage="inputs_changed")
            atomic_json(out/"result.json",state)
    return state


def audit(root,plan,rows,profile,encoded):
    import math

    out=root/RUN
    result,curve,updates=[read(out/n) for n in ("result.json","curve.json","updates.json")]
    check(result["complete"] and result["saved_reload_greedy_ids_equal"] and result["frozen_files_unchanged"]
          and len(rows)==len(curve)==result["action_records_consumed"] and len(updates)==result["optimizer_steps"]==plan["optimizer_updates"]
          and read(out/"selection.json")["order_sha256"]==identity_digest([r["id"] for r in rows])==plan["order_sha256"]
          and all((r["record"],r["update"],r["record_group_kind"],r["tokens"],r["supervised_tokens"])==
                  (i+1,i//4+1,rows[i]["record_group_kind"],len(encoded[i]["ids"]),encoded[i]["supervised_tokens"])
                  and math.isfinite(r["loss"]) for i,r in enumerate(curve))
          and all(u["step"]==i+1 and u["records"]==4 and math.isfinite(u["grad_norm"])
                  and u["learning_rate"]==plan["recipe"]["learning_rate"] for i,u in enumerate(updates)),
          "Training receipts do not reproduce the registered schedule")
    files=ordinary_files(out/"private/adapter")
    check(files==read(out/"adapter.json")["files"],"Checkpoint file mismatch")
    restored=verify_adapter(out/"private/adapter",profile,{n:files[n] for n in FILES})
    check(restored["parameters"]==result["trainable_parameters"]==plan["expected_trainable_parameters"],"Unexpected tensor count")
    with single_writer(out/"audit.lock"):
        proof={"passed":True,"protocol_sha256":sha256(root/PROTOCOL),"adapter_files_sha256":files,
               "optimizer_updates":len(updates),"adapter_cpu_verification":restored,
               "receipt_sha256":{name:sha256(out/name) for name in sorted(TRAINING_RECEIPTS)},"audit_model_generations":0,
               "audit_optimizer_updates":0,"final_test_opened":False,"weights_public":False}
        preserve(out/"integrity.json",proof)
        inherited=read(root/plan["parent_review_path"])
        counts=Counter(r["provenance"]["repository"] for r in rows)
        sources={n:dict(v,used_records=v["used_records"]+counts[n]) for n,v in inherited["sources"].items()}
        review=dict(inherited,experiment=NAME,sources=sources,actual_training_data_sha256=sha256(root/DATA),
                    training_integrity_sha256=sha256(out/"integrity.json"),checkpoint_files_sha256=files,
                    source_manifest_sha256=sha256(root/SOURCES),recorded_release_rights_complete=False)
        preserve(out/"candidate-input-review.json",review)
        audited_training(out/"candidate-input-review.json",root/PROTOCOL,root/plan["profile_path"],out/"integrity.json")
    return {"passed":True,"optimizer_updates":len(updates)}


if __name__=="__main__":
    os.umask(0o077)
    args=argparse.ArgumentParser(description=__doc__)
    args.add_argument("phase",choices=("freeze","train","audit"))
    args.add_argument("--root",type=Path,required=True)
    opt=args.parse_args()
    root=opt.root.resolve()
    if opt.phase=="freeze":
        result=freeze(root)
    else:
        plan=read(root/PROTOCOL)
        publication=read(root/JOB/"publication.json")
        check(unchanged(root,plan["frozen_files"]) and publication["protocol_sha256"]==sha256(root/PROTOCOL)
              and publication["anonymous_files_verified"] and publication["ci_conclusion"]=="success",
              "The registered training inputs or public registration differ")
        rows=read(root/DATA)
        runtime,profile,encoded=materialize(root,plan,rows)
        result=train(root,plan,rows,runtime,profile,encoded) if opt.phase=="train" else audit(root,plan,rows,profile,encoded)
    print(json.dumps(result,allow_nan=False),flush=True)
