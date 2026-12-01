"""Check the registered 065 error collection without access to private task contents."""

from hashlib import sha256
import json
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


if __name__ == "__main__":
    verified = registration()
    print(f"Verified {sum(d['training_functions'] for d in verified)} registered training functions.")
