"""Audited physical generation on 48 development tasks with a fixed language example."""
import gzip
import json
import os
from collections import Counter
from pathlib import Path

import format_study
import paired_study
from example_recipe import SOURCE_ONLY, from_source_only
from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.evaluation.sandbox import Sandbox

MODELS = ("base", "065")
original_receipt = format_study.receipt


def configure(cfg):
    design = cfg["design"]
    if design["requests"] != {"base": 48, "065": 48} or design["code_only_suffix"] != SOURCE_ONLY:
        raise ValueError("Verify the matched endpoints, cohort and request suffix before evaluation")
    generation = format_study.generation
    generation.MODELS = MODELS
    generation.key = lambda model, slot: f"example101-{model}-{slot:03d}"
    generation.expected_tasks = lambda tasks, model: tasks


def panel(cfg):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get("HF_HUB_OFFLINE") != "1":
        raise ValueError("The native scorer requires the offline CPU process")
    for key, field in (("prompts", "inputs_sha256"), ("fixtures", "fixtures_sha256")):
        if sha256(Path(cfg[key])) != cfg["design"][field]:
            raise ValueError("The registered development archive changed")
    questions, fixtures = (json.loads(gzip.decompress(Path(cfg[k]).read_bytes())) for k in ("prompts", "fixtures"))
    pairs = list(zip(questions, fixtures, strict=True))
    if (len({(f["suite"], f["fixture_slot"]) for q, f in pairs}) != 48
            or Counter(q["language"] for q, f in pairs) != {"python": 17, "javascript": 17, "cpp": 14}):
        raise ValueError("Evaluate every registered development task")
    for slot, (question, fixture) in enumerate(pairs, 1):
        task = fixture["task"]
        if (task["split"] != "development" or task["provenance"]["training_allowed"] is not False
                or question["condition"] != "worked_example"
                or (question["slot"], question["group"], question["fixture_slot"], question["language"])
                != (slot, fixture["suite"], fixture["fixture_slot"], task["language"])
                or question["prompt"] != from_source_only(task["prompt"] + SOURCE_ONLY, task["language"])):
            raise ValueError("The on-wire request must contain the chosen example and the original specification")
    executor = Path(cfg["executor"])
    if sha256(executor) != cfg["executor_sha256"]:
        raise ValueError("The native evaluator definition changed")
    runtime = format_study.generation.read(executor)
    node = Path(runtime["function_node_path"])
    if sha256(node) != runtime["function_node_sha256"]:
        raise ValueError("The pinned JavaScript runtime changed")
    return pairs, Sandbox(node, process_limit=1024)


def receipt(task, suite, slot, model, condition, response, journal, score, origin):
    return original_receipt(task, suite, slot, model, "worked_example", response, journal, score, origin)


paired_study.configure = configure
paired_study.panel = panel
paired_study.MODELS = MODELS
format_study.receipt = receipt
generate = paired_study.generate
grade = paired_study.grade
private_answers = paired_study.private_answers
