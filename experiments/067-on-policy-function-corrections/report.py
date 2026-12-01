"""Check the registered 065 error collection without access to private task contents."""

from collections import Counter
import csv
from hashlib import sha256
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def registration():
    policy = read(ROOT / "collection-policy.json")
    pools = policy["pool_order"]
    check(pools == ["mixed", "authored"] and set(pools) == set(policy["pool_designs_sha256"]),
          "The two collection batches must retain their registered order and identities.")
    designs = []
    for pool in pools:
        source = ROOT / f"{pool}-design.json"
        check(sha256(source.read_bytes()).hexdigest() == policy["pool_designs_sha256"][pool],
              "The recorded pool design differs from its registration.")
        design = read(source)
        check(design["pool"] == pool and design["adapter_experiment"] == policy["parent"] == "065",
              "Each pool uses the same registered parent.")
        check(design["sample_calls_per_task"] == 1 and design["decode"] == "greedy"
              and (design["max_input_tokens"], design["max_generated_tokens"]) == (8192, 512),
              "Every training prompt receives one greedy generation under the registered budget.")
        for counts in ("languages", "first_case_input_types", "first_case_return_types"):
            check(sum(design[counts].values()) == design["training_functions"],
                  "Every registered prompt has one count in each descriptive breakdown.")
        check(design["final_test_accesses"] == design["optimizer_updates"] == 0
              and design["weights_public"] is False, "Collection is training-only.")
        designs.append(design)
    for key in ("pretrained_model", "base_revision", "adapter_sha256", "evaluation_profile_sha256"):
        check(designs[0][key] == designs[1][key], "Both pools must use the identical model and decoder.")
    check([d["training_functions"] for d in designs] == [63, 9]
          and [d["native_assertions"] for d in designs] == [738, 50], "Incomplete function inventory.")
    held = read(ROOT / "independent-development-design.json")
    check(held["tasks"] == 9 and held["native_assertions"] == 45 and held["rejected_negative_controls"] == 9
          and held["languages"] == {"python": 3, "javascript": 3, "cpp": 3}
          and held["model_generations_at_admission"] == held["final_test_accesses"] == 0,
          "Every fresh development reference must pass and its defective control must fail.")
    check(held["arms"] == ["base", "065", "067"]
          and (held["calls_per_task_per_arm"], held["max_input_tokens"], held["max_generated_tokens"]) == (1, 8192, 512)
          and held["decode"] == "greedy" and held["prompt_suffix"] == "",
          "The prospective development comparison must use identical prompts and budgets.")
    return designs


def rows(folder, name):
    with (folder / name).open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def collection(folder):
    attempts = rows(folder, "paired-training-answers.csv")
    expected = {(d["pool"], i, m) for d in registration() for i in range(1, d["training_functions"] + 1)
                for m in ("062", "065")}
    by_key = {(r["pool"], int(r["slot"]), r["model"]): r for r in attempts}
    check(set(by_key) == expected and len(by_key) == len(attempts), "Incomplete paired training collection.")
    for (pool, slot, model), row in by_key.items():
        other = by_key[pool, slot, "065" if model == "062" else "062"]
        check(row["language"] == other["language"] and row["assertions"] == other["assertions"]
              and 0 <= int(row["passed_assertions"]) <= int(row["assertions"])
              and 0 <= int(row["output_tokens"]) <= 512, "Unmatched slot or invalid receipt.")
    result = {}
    for model in ("062", "065"):
        arm = [r for r in attempts if r["model"] == model]
        result[model] = {"tasks":len(arm), "fully_correct":sum(r["reason"] == "ok" for r in arm),
                         "collection_eligible":sum(int(r["eligible"]) for r in arm),
                         "at_generation_limit":sum(int(r["hit_limit"]) for r in arm),
                         "reasons":dict(sorted(Counter(r["reason"] for r in arm).items()))}
    changes = [(r["reason"] == "ok", by_key[p, i, "065"]["reason"] == "ok")
               for (p,i,m),r in by_key.items() if m == "062"]
    return {"by_model": result, "gains_065_vs_062": changes.count((False, True)),
            "regressions_065_vs_062": changes.count((True, False)), "native_cases": 788}


def training(folder):
    data = read(folder / "measurements.json")
    design = read(ROOT / "design.json")
    frozen = read(ROOT / "training-registration.json")
    metrics, pairs, updates, hardware = (data[k] for k in ("metrics", "records", "updates", "hardware"))
    check(metrics["complete"] and metrics["frozen_files_unchanged"] and metrics["frozen_gradients_absent"]
          and metrics["adapter_changed"] and metrics["saved_reload_greedy_ids_equal"] and not data["weights_public"]
          and not data["final_test_opened"] and metrics["development_scores"] == 0, "Incomplete training audit.")
    check(data["protocol_sha256"] == frozen["protocol_sha256"] and len(pairs) == frozen["pairs"] == design["pair_freeze"]["pairs"]
          and len(updates) == design["optimizer_updates"] == metrics["optimizer_steps"]
          and metrics["action_records_consumed"] == len(pairs), "Incorrect training counters.")
    width = design["recipe"]["pairs_per_update"]
    for i, pair in enumerate(pairs):
        check(pair["slot"] == i + 1 and pair["update"] == i // width + 1
              and all(math.isfinite(pair[k]) for k in ("loss","reference_margin","policy_margin")), "Invalid DPO curve.")
    check(hardware["samples"] == metrics["telemetry"]["samples"] and hardware["samples"] > 0,
          "Missing GPU telemetry.")
    overlap = read(folder / "pair-overlap.json")
    check(overlap["current_pairs"] == len(pairs) and 0 <= overlap["previous_exact_dpo_pairs"] <= overlap["previous_dpo_prompts"]
          <= min(len(pairs),overlap["prior_pairs"]) and overlap["different_wrong_answer_or_encoding"] ==
          overlap["previous_dpo_prompts"] - overlap["previous_exact_dpo_pairs"] and
          overlap["prompts_absent_from_065_dpo"] + overlap["previous_dpo_prompts"] == len(pairs),
          "Previously trained preference pairs must be counted explicitly.")
    return {"pairs":len(pairs), "updates":len(updates), "trainable_parameters":metrics["trainable_parameters"],
            "distinct_task_families":design["pair_freeze"]["distinct_task_families"], "by_language":dict(Counter(r["language"] for r in pairs)),
            "pipeline_seconds":metrics["finished_epoch"] - metrics["started_epoch"], "telemetry_samples":hardware["samples"],
            "saved_reload_greedy_ids_equal":metrics["saved_reload_greedy_ids_equal"], "overlap_with_065_dpo":overlap}


def development(folder):
    attempts = rows(folder, "matched-functions.csv")
    sizes = {"initial":6, "composed":12, "independent":9, "fresh":9}
    models = ("base", "065", "067")
    by_key = {(r["suite"],int(r["slot"]),r["model"]):r for r in attempts}
    expected = {(s,i,m) for s,n in sizes.items() for i in range(1,n+1) for m in models}
    check(set(by_key) == expected and len(attempts) == len(expected), "Missing or duplicate function development result.")
    reports = {}
    for name, group in [(s,[s]) for s in sizes] + [("existing",["initial","composed","independent"])]:
        openings = [(s,i) for s in group for i in range(1,sizes[s]+1)]
        scores = {m:[] for m in models}
        for s,i in openings:
            check(len({by_key[s,i,m]["language"] for m in models}) == 1, "Paired languages differ.")
            for m in models:
                row = by_key[s,i,m]
                check(row["passed"] in ("0","1") and 0 <= int(row["output_tokens"]) <= 512, "Invalid development result.")
                scores[m].append(int(row["passed"]))
        reports[name] = {"tasks":len(openings), "passed":{m:sum(v) for m,v in scores.items()},
                         "gains_vs_065":sum(b>a for a,b in zip(scores["065"],scores["067"])),
                         "regressions_vs_065":sum(b<a for a,b in zip(scores["065"],scores["067"]))}
    existing, fresh = reports["existing"]["passed"], reports["fresh"]["passed"]
    return {"panels":reports, "function_promotion_target_met":existing["067"] > existing["065"]
            and fresh["067"] >= max(fresh["base"],fresh["065"])}


if __name__ == "__main__":
    verified = registration()
    print(f"Verified {sum(d['training_functions'] for d in verified)} registered training functions.")
    for file in sorted((ROOT / "results").glob("*/summary.json")):
        summary = read(file)
        calculate = {"collection":collection, "training":training, "function-development":development}[summary["phase"]]
        check(calculate(file.parent) == summary["measurements"], "Public rows differ from their reported measurements.")
        print(f"Verified {summary['phase']}.")
