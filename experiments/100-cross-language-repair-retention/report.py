"""Check the fixed sampling population, budgets, optimizer exclusions and gates."""
from hashlib import sha256
import csv
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify():
    registration = read(HERE / "collection.json")
    plan = registration["cohorts"]["source"]
    control = read(EXPERIMENTS / "097-localized-repair-targets/training-fit-handoff.json")["cohorts"]["fit"]
    candidate = read(EXPERIMENTS / "098-native-contract-supervision/function-development.json")
    keys = ("model_id", "revision", "inputs_sha256", "fixtures_sha256", "worker_sha256", "evaluation_profile_sha256")
    assert all(plan[key] == control[key] for key in keys)
    for name, path in registration["worker_paths"].items():
        assert sha256((EXPERIMENTS.parent / path).read_bytes()).hexdigest() == plan["worker_sha256"][name]
    for key in ("adapter_files_sha256", "comparison_protocol_sha256"):
        assert plan[key] == candidate[key]
    assert plan["requests"] == {"098": 20} and plan["population"] == 20 and plan["collection_model"] == "098"
    roles = read(EXPERIMENTS / "094-multilingual-repair-sft/design.json")["collection_roles"]
    excluded = sorted(r["slot"] for r in roles if r["role"] == "reserved")
    assert registration["optimizer_excluded_slots_093"] == excluded == [1, 11, 17]
    assert registration["budget"] == {"calls": 1, "input_tokens": 8192, "output_tokens": 512, "native_replays": 2}
    assert registration["function_gate"] == {"existing": [17, 27], "fresh": [7, 9], "transfer_reported": 12}
    assert plan["official_final_accesses"] == registration["official_final_accesses"] == 0
    assert registration["weights_public"] is False
    if (HERE / "design.json").exists():
        design = read(HERE / "design.json")
        assert design["parent_checkpoint"] == "098-native-contract-supervision"
        assert design["parent_adapter_sha256"] == candidate["adapter_files_sha256"]["098"]
        assert (design["updates"], design["total_records"], design["repository_actions"]) == (10, 40, 10)
        assert sum(design["distinct_training_programs"]["retain"].values()) == 10
        assert design["distinct_training_programs"]["repair"]["python"] == 3
        assert design["development"]["function_gate"] == {"existing": 17, "fresh": 7}
        assert design["official_final_accesses"] == 0 and not design["weights_public"]
        scores = HERE / "parent-collection.csv"
        assert sha256(scores.read_bytes()).hexdigest() == design["parent_collection_results_sha256"]
        with scores.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert [int(r["slot"]) for r in rows] == list(range(1, 21))
        for row in rows:
            if int(row["slot"]) in excluded:
                assert row["optimizer_role"] == "excluded"
            if row["optimizer_role"] in ("repair", "retain"):
                assert row["replay_agrees"] == "True" and row["hit_limit"] == "False"
                assert (row["parent_passed"] == "True") == (row["optimizer_role"] == "retain")
    token_file = HERE / "training-registration.json"
    if token_file.exists():
        bound = read(token_file)
        assert bound["registered_updates"] == 10 and bound["training_records"] == 40
        assert bound["optimizer_updates_at_registration"] == bound["official_final_accesses"] == 0
        assert all(bound["tokens_by_label_mode"][m] > 0 for m in ("whole", "edit", "retain", "action"))


if __name__ == "__main__":
    verify()
