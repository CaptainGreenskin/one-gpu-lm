"""Check the fixed sampling population, budgets, optimizer exclusions and gates."""
from hashlib import sha256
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


if __name__ == "__main__":
    verify()
