"""Recompute the anonymous collection results without model weights or training fixtures."""
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
NATIVE_REASONS = {'ok', 'wrong_answer', 'runtime_error', 'compile_error', 'invalid_output'}


def read(path):
    return json.loads(path.read_bytes())


def flag(value):
    if value in (True, 'True'):
        return True
    if value in (False, 'False'):
        return False
    raise ValueError('Invalid replay or generation flag')


def disposition(row):
    pairs = [(int(row[k + '_passed']), int(row[k + '_cases'])) for k in ('legacy', 'additional')]
    if any(not 0 <= passed <= cases or cases <= 0 for passed, cases in pairs):
        raise ValueError('Invalid scored case count')
    errors = row['execution_errors']
    if isinstance(errors, str):
        errors = json.loads(errors)
    if not flag(row['replay_agrees']):
        return 'disagreement'
    if set(errors) - {'runtime_error'} or {row[k + '_reason'] for k in ('legacy', 'additional')} - NATIVE_REASONS:
        return 'unusable_execution'
    full = all(passed == cases for passed, cases in pairs)
    if int(row['output_tokens']) == 512 or flag(row['hit_limit']):
        return 'complete_at_cap' if full else 'incomplete_at_cap'
    if full:
        return 'complete'
    return 'verified_miss'


def data_role(row):
    if row['use'] == 'probe_only':
        return 'reserved'
    return {'verified_miss': 'repair', 'complete': 'retention'}.get(disposition(row), 'excluded')


def summarize(rows):
    counts = Counter(data_role(r) for r in rows)
    new_repairs = [r for r in rows if r['origin'] == 'new' and data_role(r) == 'repair']
    languages = sorted({r['language'] for r in new_repairs})
    return {'roles': dict(counts), 'outcomes': dict(Counter(disposition(r) for r in rows)),
            'fresh_eligible_repair_families': len(new_repairs), 'fresh_repair_languages': languages,
            'enough_for_mixed_training': len(new_repairs) >= 4 and len(languages) >= 2,
            'fully_passing_calls': sum(disposition(r) in ('complete', 'complete_at_cap') for r in rows)}


def validate():
    design = read(ROOT / 'design.json')
    cohort = design['cohort']
    assert [r['slot'] for r in cohort] == list(range(1, 21))
    fresh = [r for r in cohort if r['origin'] == 'new']
    held = [r for r in cohort if r['use'] == 'probe_only']
    assert len(fresh) == 18 and len(held) == 3 and all(r in fresh for r in held)
    assert Counter(r['language'] for r in fresh) == dict.fromkeys(('python', 'javascript', 'cpp'), 6)
    assert {r['language'] for r in held} == {'python', 'javascript', 'cpp'}
    assert sum(r['legacy_cases'] + r['additional_cases'] for r in cohort) == 520
    assert all((r['legacy_cases'], r['additional_cases']) == (12, 12) for r in fresh)
    assert (design['calls_per_program'], design['max_input_tokens'], design['max_output_tokens']) == (1, 8192, 512)
    assert design['model_generations_at_registration'] == design['official_final_accesses'] == 0
    assert design['minimum_fresh_repair_families'] == 4 and design['minimum_fresh_repair_languages'] == 2
    for name, expected in design['worker_files_sha256'].items():
        assert hashlib.sha256((ROOT.parents[1] / name).read_bytes()).hexdigest() == expected
    handoff = ROOT / 'collection-handoff.json'
    if handoff.exists():
        fixed = read(handoff)
        assert fixed['rule_sha256'] == hashlib.sha256((ROOT / 'design.json').read_bytes()).hexdigest()
        assert fixed['native_reference_case_executions'] == 2080
        spec = fixed['cohorts']['collection']
        assert spec['requests'] == {'091': 20} and spec['population'] == 20 and spec['collection_model'] == '091'
        assert spec['inputs_sha256'] == design['requests_sha256'] and spec['official_final_accesses'] == 0
    for path in ROOT.glob('results/*/collection.csv'):
        with path.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == len(cohort) and handoff.is_file()
        for r, original in zip(rows, cohort, strict=True):
            assert all(str(original[k]) == r[k] for k in original)
            assert 0 < int(r['input_tokens']) <= 8192 and 0 <= int(r['output_tokens']) <= 512
            assert r['outcome'] == disposition(r) and r['role'] == data_role(r)
            assert 0 < int(r['reference_target_tokens']) <= 512
            assert len(r['response_sha256']) == 64
            if original['origin'] == 'new':
                assert (int(r['mutant_legacy_passed']), int(r['mutant_additional_passed'])) == (8, 8)
        measured = read(path.parent / 'summary.json')
        assert measured['distribution'] == summarize(rows)
        assert measured['reference_and_mutation_case_executions'] == 2080
        assert measured['physical_model_calls'] == 20 and measured['double_replayed_programs'] == 20
        assert measured['optimizer_updates'] == measured['official_final_accesses'] == 0
        assert measured['eligible_programs'] == sum(r['role'] in ('repair', 'retention') for r in rows)
        with (path.parent / 'telemetry.csv').open(newline='') as stream:
            assert len(list(csv.DictReader(stream))) == measured['hardware']['samples']
    extra = ROOT / 'localized-replay-design.json'
    if extra.exists():
        rules = read(extra)
        assert rules['original_cases'] == 280 and rules['additional_disjoint_cases'] == 240
        assert len(set(rules['training_slots'])) == len(rules['training_slots']) == 10
        assert rules['replays_per_arm'] == 2 and rules['arms'] == ['original','edited','project_reference']
        assert rules['model_calls'] == rules['optimizer_updates'] == rules['official_final_accesses'] == 0
        assert hashlib.sha256((ROOT / 'localized_replay.py').read_bytes()).hexdigest() == rules['worker_sha256']['localized.py']
    for path in ROOT.glob('results/*/localized-scores.csv'):
        rules = read(extra)
        with path.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        summary = read(path.parent / 'summary.json')
        assert [int(r['slot']) for r in rows] == rules['training_slots']
        assert sum(int(r['original_cases']) for r in rows) == 280 and all(int(r['new_cases'])==24 for r in rows)
        for r in rows:
            total = int(r['original_cases'])+int(r['new_cases'])
            assert int(r['reference_passed'])==total and int(r['original_original_passed'])<int(r['original_cases'])
            for arm in ('reference','edited'):
                nums = [int(r[arm+'_'+k]) for k in ('edit_and_anchor_tokens','interval_tokens','answer_tokens')]
                assert 0 < nums[0] <= nums[1] <= nums[2]
            assert flag(r['verified'])==(flag(r['edited_stable']) and int(r['edited_original_passed'])==int(r['original_cases'])
                                          and int(r['edited_new_passed'])==int(r['new_cases']) and int(r['edited_answer_tokens'])<=512)
        assert summary['verified_edits']==sum(flag(r['verified']) for r in rows)
        assert summary['reference_interval_tokens']==sum(int(r['reference_interval_tokens']) for r in rows)
        assert summary['edited_interval_tokens']==sum(int(r['edited_interval_tokens']) for r in rows)
        assert summary['edited_hunk_and_anchor_tokens']==sum(int(r['edited_edit_and_anchor_tokens']) for r in rows)
        assert summary['model_generations']==summary['optimizer_updates']==summary['official_final_accesses']==0


if __name__ == '__main__':
    validate()
    print('Verified the prospective training collection and all published native outcomes.')
