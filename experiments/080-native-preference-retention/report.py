"""Validate the registered comparison and reproduce its available anonymous measurements."""
import csv
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from objective import schedule, token_positions
from paired import gate, language_scores, paired


def check_rules():
    rules = json.loads((ROOT / "preregistration.json").read_bytes())
    assert rules["recipe"]["pairs_per_update"] == 2 and rules["recipe"]["epochs"] == 1
    assert rules["development"]["function_gate"] == {"existing": 17, "fresh": 7}
    assert rules["development"]["condition"] == "code_only"
    assert token_positions(3, 4, 16) == [2]
    assert token_positions(7, 11, 16) == [6, 7, 8, 9]
    assert token_positions(20, 120, 3) == [19, 68, 118]
    for n_pairs, n_program, n_repo in [(1, 6, 3), (11, 1, 2), (8, 10, 3)]:
        cols = {"correction": n_pairs, "program": n_program, "repository": n_repo}
        rows = [{"kind": kind, "id": kind + str(i)} for kind, n in cols.items() for i in range(n)]
        batches = schedule(rows, 2)
        assert batches == schedule(list(reversed(rows)), 2)
        for kind, n in cols.items():
            used = [key for step in batches for key in step[kind]]
            assert set(used) == {r["id"] for r in rows if r["kind"] == kind}
            assert len(used) == (n if kind == "correction" else max(n, len(batches)))
    return rules


def output_checks(rules):
    control = ROOT / 'control-audit.json'
    if control.exists():
        saved = json.loads(control.read_bytes())
        previous = ROOT.parent / '078-function-format-transfer' / 'results' / '2026-12-02-format-transfer' / 'paired-scores.csv'
        from hashlib import sha256
        assert sha256(previous.read_bytes()).hexdigest() == saved['score_csv_sha256']
        with previous.open(newline='') as stream:
            controls = [r for r in csv.DictReader(stream) if r['condition'] == 'code_only']
        panels = paired(controls, ('base','065'))
        assert saved['controls'] == len(controls) == 96 and saved['distinct_requests'] == 48
        assert saved['scores'] == {s:{m:v['passed'] for m,v in p['models'].items()} for s,p in panels.items()}
    for file in (ROOT/'results').glob('*/training-evidence.json'):
        raw = json.loads(file.read_bytes())
        summary = json.loads((file.parent/'summary.json').read_bytes())
        registration = json.loads((ROOT/'training-registration.json').read_bytes())
        updates, records = raw['updates'], raw['records']
        assert raw['protocol_sha256'] == registration['protocol_sha256'] == summary['training_protocol_sha256']
        assert raw['integrity_sha256'] == summary['training_integrity_sha256'] and summary['independently_restored']
        assert len(updates) == summary['optimizer_steps'] == registration['registered_updates']
        assert len(records) == summary['training_occurrences'] == registration['training_records']
        assert sum(r['tokens'] for r in records) == registration['input_tokens']
        assert sum(r['supervised_tokens'] for r in records) == registration['supervised_tokens']
        from pair_profile import summarize
        with (file.parent/'preference-pairs.csv').open(newline='') as stream:
            profiles = summarize(list(csv.DictReader(stream)))
        assert profiles == json.loads((file.parent/'preference-profile.json').read_bytes())
        assert profiles['all']['pairs'] == registration['counts']['correction']
        with (file.parent/'post-update.csv').open(newline='') as stream:
            diagnostics=list(csv.DictReader(stream))
        assert len(diagnostics)==sum(registration['counts'].values())
        pairs=[v for v in diagnostics if v['kind']=='correction']
        assert all(math.isclose(float(v['final_margin'])-float(v['parent_margin']),float(v['margin_change'])) for v in pairs)
        post=summary['post_update_training_only']
        from statistics import median
        assert len(pairs)==post['pairs']==registration['counts']['correction']
        assert sum(float(v['margin_change'])>0 for v in pairs)==post['preference_margins_increased']
        assert median(float(v['margin_change']) for v in pairs)==post['median_margin_change']
        for kind in ('program','repository'):
            anchors=[v for v in diagnostics if v['kind']==kind]
            assert len(anchors)==registration['counts'][kind]
            assert all(0<int(v['positions'])<=rules['recipe']['anchor_positions'] for v in anchors)
            assert median(float(v['final_forward_kl']) for v in anchors)==post['median_anchor_kl'][kind]
        for i,update in enumerate(updates,1):
            micro = [r for r in records if r['update'] == i]
            assert update['step'] == i and update['records'] == len(micro)
            for kind, field in [('correction','dpo_loss'),('program','program_kl'),('repository','repository_kl')]:
                values = [r['loss'] for r in micro if r['record_group_kind'] == kind]
                assert values and math.isclose(update[field],sum(values)/len(values),abs_tol=1e-8)
            expected = update['dpo_loss'] + rules['recipe']['kl_weight']*(update['program_kl']+update['repository_kl'])/2
            assert math.isfinite(update['grad_norm']) and math.isclose(update['objective'],expected,abs_tol=1e-8)
    for file in (ROOT/'results').glob('*/paired-scores.csv'):
        with file.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        panels = paired(rows)
        actual = json.loads((file.parent/'summary.json').read_bytes())
        assert panels == actual['panels'] and gate(panels,rules['development']['function_gate']) == actual['function_gate_passed']
        with (file.parent/'language-scores.csv').open(newline='') as stream:
            lang = list(csv.DictReader(stream))
        assert lang==[{k:str(v) for k,v in row.items()} for row in language_scores(rows)]
        assert actual['new_model_calls'] == 48 and actual['previous_matched_controls'] == 96
        assert actual['official_final_accesses'] == 0
        coverage_file = file.parent/'case-coverage.json'
        if coverage_file.is_file():
            from case_coverage import coverage
            assert coverage(rows) == json.loads(coverage_file.read_text())


if __name__ == "__main__":
    output_checks(check_rules())
    print("Verified the frozen recipe, matched controls, and available training and development measurements.")
