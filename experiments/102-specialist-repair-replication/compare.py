"""Freeze paired openings and run both physical checkpoints using the original 065 repair pipeline."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from one_gpu_lm.common.receipts import sha256 as file_hash
from one_gpu_lm.common.runstate import atomic_json, gpu_lock_path, identity_digest, single_writer, utc
from one_gpu_lm.common.telemetry import Telemetry
from one_gpu_lm.common.tokenization import encode_prefix
from one_gpu_lm.models.verify import verify_model
from one_gpu_lm.serving.request_journal import RequestJournal
from one_gpu_lm.verified.historic_policy import initial_messages
from one_gpu_lm.verified.historic_tasks import prepare
from one_gpu_lm.verified.resilient_backend_control import JournalBackend
from one_gpu_lm.verified.resilient_rollout import run as rollout
from one_gpu_lm.verified.rollout import normalization
from one_gpu_lm.verified.sandbox import Sandbox


def read(path):
    return json.loads(Path(path).read_bytes())


def context(cfg):
    from transformers import AutoTokenizer
    root = Path.cwd()
    sys.path.insert(0, str(root / "experiments/039-release-development"))
    from recovery import served_weight_hashes
    from run import effective, prefix_prompt, reference_protocol

    stage = Path(cfg["stage"])
    admissions = read(stage / "native-admission.json")
    assert admissions["phase"] == "complete" and len(admissions["selected"]) == 8
    assert admissions["official_final_accesses"] == admissions["model_calls"] == 0
    assert file_hash(stage / "native-admission.json") == cfg["admission_sha256"]
    assert file_hash(stage / "selected.private.json") == admissions["selected_sha256"]
    assert file_hash(stage / "verified-runtime.json") == admissions["runtime_sha256"]
    rows = read(stage / "selected.private.json")
    cases = {c["task"]["id"]: c for c in rows}
    runtime = read(root / "private/parent-runtime.json")
    tokenizer = AutoTokenizer.from_pretrained(runtime["model"], local_files_only=True, trust_remote_code=False)
    common = reference_protocol(root)
    profile = read(root / common["evaluation_profile_path"])
    budget = common["evaluation_budget"]
    protocol = cfg["protocol"]
    assert all(protocol[k] == value for k, value in budget.items())
    assert common["revision"] == protocol["base_revision"] and common["model_id"] == protocol["base"]
    handoff = root / "private/comparison-065/function-diagnostic-protocol.json"
    assert file_hash(handoff) == cfg["physical_adapter_handoff_sha256"]
    adapter = read(handoff)
    files = adapter["all_adapter_files_sha256"]
    assert files["adapter_model.safetensors"] == protocol["adapter_weights_sha256"]
    protocols = {"base": effective(common, "base"), "065": effective(dict(common, adapter_directory=adapter["adapter_directory"],
                all_adapter_files_sha256=files, adapter_sha256=served_weight_hashes(files)), "candidate")}
    data = stage / "data"
    frozen = []
    active = []
    with TemporaryDirectory(dir=stage) as tmp:
        for n, key in enumerate(admissions["selected"], 1):
            case = cases[key]
            raw, source = case["task"], case["source"]
            assert raw["split"] == "development" and source["approved_for"]["training"] is False
            controls = stage / "admission-cases" / source["source_id"]
            proof = read(controls / "verdict.json")
            assert proof["admitted"] and proof["case_sha256"] == identity_digest(case)
            native = controls / "0-parent.private.json"
            assert file_hash(native) == next(g["sha256"] for g in proof["grades"] if g["label"] == "0-parent")
            task = prefix_prompt(root, common, raw, read(native))
            opening = initial_messages(task, common["agent_policy"], budget)
            ids = encode_prefix(tokenizer, opening, profile["chat_template_kwargs"], common["agent_policy"]["format"])[0]
            assert 0 < len(ids) <= budget["max_input_tokens"]
            before = prepare(data / "snapshots" / source["source_id"], Path(tmp) / f"t{n:02d}", source, task)
            frozen.append({"task": f"T{n:02d}", "family": f"F{(n-1)//2+1:02d}", "language": source["language"],
                           "opening_sha256": identity_digest(ids), "input_tokens": len(ids), "case_sha256": identity_digest(case),
                           "workspace_sha256": identity_digest(before), "native_control_sha256": file_hash(controls / "verdict.json")})
            active.append((task, source, before))
    assert Counter(x["language"] for x in frozen) == {"python":4, "javascript":4}
    enrollment = {"slots": frozen, "selected_sha256": admissions["selected_sha256"], "runtime_sha256": admissions["runtime_sha256"],
                  "profile_sha256": common["evaluation_profile_sha256"], "agent_policy_sha256": identity_digest(common["agent_policy"]),
                  "admission_sha256": cfg["admission_sha256"], "model_calls_before_freeze": 0, "official_final_accesses": 0}
    return enrollment, active, protocols, runtime, tokenizer, profile, common


def preflight(cfg):
    return context(cfg)[0]


def audit(root, stage, out, state, active, enrolled, protocols, tokenizer, profile):
    prior = root / "experiments/035-edit-bottleneck"
    sys.path.insert(0, str(prior))
    examiner = runpy.run_path(str(prior / "audit.py"))["audited_row"]
    norm = normalization(root)
    lifecycles = {b["index"]: b for b in state["backends"]}
    rows, seen = [], {}
    with TemporaryDirectory(dir=stage) as tmp:
        for item in state["records"]:
            model, n = item["model"], item["number"]
            folder = out / "actors" / item["run_id"]
            trace, result = read(folder / "trajectory.json"), read(folder / "result.json")
            backend = lifecycles[result["backend_index"]]
            archive = out / "private/backends" / f"{backend['index']:04d}-{backend['role']}"
            assert trace["backend"] == read(archive / "served-artifact.json")
            assert backend["role"] == ("base" if model == "base" else "student")
            task, source, before = active[n-1]
            row, opening, requests = examiner(root, stage / "data", folder, result, task, source, protocols[model],
                  profile, tokenizer, norm, RequestJournal(archive / "requests"), Path(tmp) / item["run_id"], before, backend)
            slot = enrolled["slots"][n-1]
            assert opening == slot["opening_sha256"] and trace["steps"][0]["generation"]["input_tokens"] == slot["input_tokens"]
            previously = seen.setdefault(backend["index"], set())
            assert not (requests & previously)
            previously.update(requests)
            rows.append({"task": slot["task"], "family": slot["family"], "language": slot["language"], "model": model,
                         "passed": row["completed_repair"], "audit": row["audit_passed"], "calls": row["attempted_calls"],
                         "input_tokens": row["input_tokens"], "output_tokens": row["generated_tokens"],
                         "first_edit_call": row["first_edit_call"], "no_edit": row["no_edit"],
                         "correct_without_submission": row["correct_without_submission"], "timeout_recovered": row["timeout_recovered"],
                         "submit_call": row["attempted_calls"] if row["completed_repair"] else None,
                         "opening_sha256": opening, "actor_seconds": row["actor_seconds"]})
    for index, used in seen.items():
        lifecycle = lifecycles[index]
        path = out / "private/backends" / f"{index:04d}-{lifecycle['role']}" / "requests"
        assert {p.name for p in path.iterdir() if p.is_dir()} == used
    assert len(rows) == 16 and all(r["audit"] for r in rows)
    return rows


def run(cfg):
    root, stage, out = Path.cwd(), Path(cfg["stage"]), Path(cfg["out"])
    enrollment, active, protocols, runtime, tokenizer, profile, common = context(cfg)
    assert enrollment == cfg["enrollment"]
    assert file_hash(Path(cfg["worker"])) == cfg["worker_sha256"]
    sandbox = Sandbox(read(stage / "verified-runtime.json"), common["evaluation_budget"]["max_tool_seconds"])
    out.mkdir(exist_ok=True, parents=True)
    (out / "actors").mkdir(exist_ok=True)
    status = out / "status.json"
    if status.exists():
        state = read(status)
        assert state["enrollment_sha256"] == identity_digest(enrollment)
        if state["phase"] == "complete":
            return
        if any(p.is_dir() and not (p / "result.json").is_file() for p in (out / "actors").iterdir()):
            raise RuntimeError("Inspect the preserved in-flight journal before resuming an unfinished actor")
    else:
        state = {"phase": "ready", "started_utc": None, "records": [], "backends": [], "official_final_accesses": 0,
                 "optimizer_updates": 0, "enrollment_sha256": identity_digest(enrollment)}
    def save():
        atomic_json(status, state)
    with single_writer(gpu_lock_path()):
        assert not subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader,nounits"], text=True).strip()
        if not state["started_utc"]:
            state["started_utc"] = utc()
        state["phase"] = "loading"
        save()
        verify_model(runtime["model"], root / common["model_manifest_path"], profile)
        backend = JournalBackend(root, out, runtime, common, state["backends"])
        backend.number = max([0] + [r["index"] for r in state["backends"]])
        backend.changed = save
        monitor = Telemetry(out / "telemetry.csv", "paired-repository-development")
        monitor.start()
        try:
            # Each family supplies two tasks. Alternate which model runs first on its pair.
            schedule = [(m, n) for g in range(4) for m in (("base","065") if g % 2 == 0 else ("065","base")) for n in (2*g+1,2*g+2)]
            for model, n in schedule:
                rid = f"repo102-{model}-{n:02d}"
                folder = out / "actors" / rid
                if folder.is_dir() and (folder / "result.json").exists():
                    assert any(i["run_id"] == rid for i in state["records"])
                    continue
                role = "base" if model == "base" else "student"
                backend.protocol = protocols[model]
                socket = backend.ensure(role, time.time() + 1200)
                task, source, before = active[n-1]
                state.update(phase="evaluating", current={"model": model, "number": n})
                save()
                result = rollout(root, stage / "data", task, source, socket, sandbox, backend.protocol, folder,
                                 role + "_current", journal_path=backend.journal_path, recovery_seconds=180)
                backend.check_exclusive()
                result.update(run_id=rid, task_number=n, contrast_arm="base" if model == "base" else "candidate",
                              backend_index=backend.number, repetition=0, block=(n-1)//2+1)
                atomic_json(folder / "result.json", result)
                state["records"].append({"run_id":rid,"model":model,"number":n})
                save()
        finally:
            backend.stop()
            state["telemetry"] = monitor.stop()
            state["gpu_finished_utc"] = utc()
            save()
    state["phase"] = "auditing"
    save()
    rows = audit(root, stage, out, state, active, enrollment, protocols, tokenizer, profile)
    state.update(phase="complete", rows=rows, finished_utc=utc(), verified_requests=sum(r["calls"] for r in rows))
    save()
