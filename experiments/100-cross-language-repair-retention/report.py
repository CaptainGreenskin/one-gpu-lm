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
    for measured in HERE.glob("results/*/training-evidence.json"):
        frozen = read(token_file)
        physical = read(measured)
        assert physical["protocol_sha256"] == frozen["protocol_sha256"] and not physical["final_test_opened"]
        with (measured.parent / "records.csv").open(newline="") as stream:
            records = list(csv.DictReader(stream))
        assert [row["label_mode"] for row in records] == ["whole", "edit", "retain", "action"] * 10
        assert sum(int(row["tokens"]) for row in records) == frozen["input_tokens"]
        assert sum(int(row["supervised_tokens"]) for row in records) == frozen["supervised_tokens"]
    for measured in HERE.glob("results/*/paired-scores.csv"):
        with measured.open(newline="") as stream:
            measurements = list(csv.DictReader(stream))
        arms = ("base", "097", "098", "100")
        by_task = {}
        for row in measurements:
            key = (row["suite"], int(row["slot"]))
            answers = by_task.setdefault(key, {})
            assert row["model"] not in answers
            answers[row["model"]] = row
        assert len(by_task) == 48 and all(set(v) == set(arms) for v in by_task.values())
        summary = read(measured.parent / "summary.json")
        for group, suites, n in (("existing", ("initial", "composed", "independent"), 27),
                                 ("fresh", ("fresh",), 9), ("transfer", ("transfer",), 12)):
            tasks = {t for t in by_task if t[0] in suites}
            assert len(tasks) == n
            solved = {}
            for arm in arms:
                solved[arm] = {t for t in tasks if by_task[t][arm]["passed"] == "True"
                               and by_task[t][arm]["native_replay_agrees"] == "True"}
            assert summary["passed"][group] == {arm: len(passed) for arm, passed in solved.items()}
            for arm in arms[:-1]:
                assert summary["candidate_vs"][group][arm] == {"gains": len(solved["100"]-solved[arm]),
                                                               "regressions": len(solved[arm]-solved["100"])}
        assert summary["function_gate_passed"] == (summary["passed"]["existing"]["100"] >= 17
                                                   and summary["passed"]["fresh"]["100"] >= 7)
        assert (summary["new_model_calls"], summary["new_native_replays"], summary["official_final_accesses"]) == (48, 96, 0)


if __name__ == "__main__":
    verify()
