"""Run score-free native admission on private, pinned development snapshots."""
from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile

from one_gpu_lm.common.receipts import sha256 as file_hash
from one_gpu_lm.common.runstate import atomic_json, identity_digest
from one_gpu_lm.verified.historic_admit import semantic_failure
from one_gpu_lm.verified.historic_tasks import prepare, grade
from one_gpu_lm.verified.sandbox import Sandbox


def read(path):
    return json.loads(Path(path).read_bytes())


def extract(archive, destination, expected):
    assert file_hash(archive) == expected
    destination.mkdir(exist_ok=True)
    with tarfile.open(archive, "r:gz") as bundle:
        seen = set()
        for obj in bundle:
            name = PurePosixPath(obj.name)
            if (not obj.isfile() or name.is_absolute() or ".." in name.parts or obj.name in seen
                    or obj.size > 8 * 1024 * 1024 or str(name) != obj.name):
                raise ValueError("Unexpected snapshot archive member")
            seen.add(obj.name)
            dest = destination / name
            content = bundle.extractfile(obj).read()
            assert len(content) == obj.size
            dest.parent.mkdir(exist_ok=True, parents=True)
            if dest.exists():
                assert dest.read_bytes() == content
            else:
                dest.write_bytes(content)


def mirror(original, destination, expected):
    destination.parent.mkdir(exist_ok=True, parents=True)
    if not destination.exists():
        try:
            os.link(original, destination)
        except OSError:
            shutil.copyfile(original, destination)
    if not destination.is_file() or destination.is_symlink() or file_hash(destination) != expected:
        raise ValueError("Unable to reproduce the pinned runtime tree")


def runtime(stage, plan):
    paths = plan["original_runtime"]
    base = Path(paths["path"])
    assert file_hash(base) == paths["sha256"]
    original = read(base)
    overlay = stage / "dependency-files"
    spec = plan["runtime"]
    extract(stage / spec["name"], overlay, spec["sha256"])
    runtime_root = stage / "runtime-roots"
    final = stage / "verified-runtime.json"
    if not final.exists():
        mounts = []
        roots = []
        incoming = {p["destination"]: p for p in original.get("mount_roots", [])}
        for x in original["mounts"]:
            name = PurePosixPath(x["destination"])
            stem = next(k for k in ("/usr/bin", "/lib", "/lib64", "/opt/python", "/opt/node") if str(name).startswith(k + "/"))
            if stem in ("/opt/python", "/opt/node") or stem not in incoming:
                target = runtime_root / str(name).lstrip("/")
                mirror(Path(x["source"]), target, x["sha256"])
                mounts.append(dict(x, source=str(target.resolve())))
            else:
                mounts.append(x)
        for stem in ("/usr/bin", "/lib", "/lib64", "/opt/python", "/opt/node"):
            if stem in ("/opt/python", "/opt/node") or stem not in incoming:
                roots.append({"source": str((runtime_root / stem.lstrip("/")).resolve()), "destination": stem})
            else:
                roots.append(incoming[stem])
        for p in overlay.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(overlay)
            if rel.parts[0] not in ("python", "node_modules"):
                continue
            dest = (Path("/opt/python/candidate102") / Path(*rel.parts[1:]) if rel.parts[0] == "python"
                    else Path("/opt/node/candidate102") / rel)
            target = runtime_root / str(dest).lstrip("/")
            h = file_hash(p)
            mirror(p, target, h)
            mounts.append({"source": str(target.resolve()), "destination": str(dest), "sha256": h})
        atomic_json(final, dict(original, mounts=mounts, mount_roots=roots))
    return Sandbox(read(final), 60), final


def passes(result, language):
    if result["reason"] != "ok" or result["returncode"] != 0:
        return False
    pattern = r"\b[1-9]\d* passed\b" if language == "python" else r"(?m)^(?:ok\s+\d+\b|# pass\s+[1-9]\d*)"
    return re.search(pattern, result["output"]) is not None


def fails(result):
    if not semantic_failure(result):
        return False
    return re.search(r"AssertionError|(?m:^E\s+assert\b)|operator:\s*(?:equal|deepEqual|strictEqual|ok|notEqual)|expected:.*\n\s*actual:", result["output"]) is not None


def evaluate(case, stage, sandbox):
    t, s = case["task"], case["source"]
    assert len(t["editable_files"]) == 1 and len(t["mutations"]) == 1 and s["approved_for"]["training"] is False
    snapshot = stage / "data" / "snapshots" / s["source_id"]
    for name, h in s["files"].items():
        mirror(stage / "input-files" / "blobs" / h, snapshot / name, h)
    folder = stage / "admission-cases" / s["source_id"]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "verdict.json"
    if path.exists():
        saved = read(path)
        assert saved["case_sha256"] == identity_digest(case)
        return saved
    grades = []
    for repeat in range(2):
        for label, broken in (("fixed", False), ("parent", True)):
            slot = str(repeat) + "-" + label
            where = folder / slot
            if where.exists():
                shutil.rmtree(where)
            before = prepare(snapshot, where, s, t, broken=broken, hidden=True)
            score = sandbox.execute(where, t["grading_command"])
            good = fails(score) if broken else passes(score, s["language"])
            atomic_json(folder / (slot + ".private.json"), score)
            grades.append({"label": slot, "ok": good, "status": score["reason"], "sha256": file_hash(folder / (slot + ".private.json"))})
            if not good:
                result = {"admitted": False, "reason": "unverified_" + label, "case_sha256": identity_digest(case), "grades": grades}
                atomic_json(path, result)
                return result
    for name in t["editable_files"]:
        shutil.copyfile(snapshot / name, where / name)
    clean = folder / "clean-grader"
    if clean.exists():
        shutil.rmtree(clean)
    score = grade(snapshot, clean, s, t, where, before, sandbox.execute)
    assert score["passed"]
    result = {"admitted": True, "reason": "verified", "case_sha256": identity_digest(case), "grades": grades,
              "clean_grader_sha256": identity_digest(score)}
    atomic_json(path, result)
    return result


def run(stage, plan, protocol):
    stage = Path(stage)
    assert protocol["training_updates"] == protocol["formal_final_accesses"] == 0
    d = plan["data"]
    extract(stage / d["name"], stage / "input-files", d["sha256"])
    cases = read(stage / "input-files/cases.json")
    sandbox, checked = runtime(stage, plan)
    status = stage / "native-admission.json"
    state = {"phase": "admitting", "rows": [], "selected": [], "runtime_sha256": file_hash(checked),
             "packet_sha256": identity_digest(plan), "protocol_sha256": identity_digest(protocol), "model_calls": 0, "official_final_accesses": 0}
    atomic_json(status, state)
    seen_tests, seen_fixes = set(), set()
    for language, families in protocol["candidate_families"].items():
        admitted_families = 0
        for family in families:
            members = [c for c in cases if c["source"]["repository"].casefold() == family.casefold()]
            assert [m["rank"] for m in members] == sorted(m["rank"] for m in members)
            retained, new_tests, new_fixes = [], set(), set()
            for case in members:
                s, t = case["source"], case["task"]
                assert s["language"] == language
                test_id = identity_digest(sorted(s["test_patch_sha256"].values()))
                fix_id = identity_digest([(m["before"], m["after"]) for m in t["mutations"]])
                if test_id in (seen_tests | new_tests) or fix_id in (seen_fixes | new_fixes):
                    proof = {"admitted": False, "reason": "duplicate", "case_sha256": identity_digest(case)}
                else:
                    proof = evaluate(case, stage, sandbox)
                state["rows"].append({"family": family, "language": language, "case": t["id"], "rank": case["rank"], **proof})
                if proof["admitted"]:
                    retained.append(t["id"])
                    new_tests.add(test_id)
                    new_fixes.add(fix_id)
                atomic_json(status, state)
                if len(retained) == 2:
                    break
            if len(retained) == 2:
                state["selected"].extend(retained)
                seen_tests.update(new_tests)
                seen_fixes.update(new_fixes)
                admitted_families += 1
            if admitted_families == 2:
                break
    state["phase"] = "complete" if len(state["selected"]) == 8 else "incomplete_cohort"
    selected = [c for c in cases if c["task"]["id"] in state["selected"]]
    assert len(selected) == len(set(state["selected"])) == len(state["selected"])
    if len(selected) == 8:
        assert Counter(c["source"]["language"] for c in selected) == {"python": 4, "javascript": 4}
    atomic_json(stage / "selected.private.json", selected)
    state["selected_sha256"] = file_hash(stage / "selected.private.json")
    atomic_json(status, state)
    return state
