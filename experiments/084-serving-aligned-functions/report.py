"""Recompute the dispositions of real training-source programs from public outcome counts."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
FIELDS = ('model','slot','source_slot','language','legacy_cases','legacy_passed','legacy_reason',
          'additional_cases','additional_passed','additional_reason','execution_errors','replay_agrees',
          'input_tokens','output_tokens','hit_limit','generation_seconds','outcome')


def boolean(value):
    if value in (True, 'True'):
        return True
    if value in (False, 'False'):
        return False
    raise ValueError('Invalid recorded boolean')


def disposition(row):
    original, extra = int(row['legacy_cases']), int(row['additional_cases'])
    first, second = int(row['legacy_passed']), int(row['additional_passed'])
    n = int(row['output_tokens'])
    if not (original > 0 and extra > 0 and 0 <= first <= original and 0 <= second <= extra and 0 <= n <= 512):
        raise ValueError('Invalid native case counts or output budget')
    if not boolean(row['replay_agrees']):
        return 'replay_disagreement'
    complete = first + second == original + extra
    if n == 512 or boolean(row['hit_limit']):
        return 'complete_at_cap' if complete else 'incomplete_at_cap'
    if complete:
        return 'complete'
    errors = row['execution_errors']
    if isinstance(errors, str):
        errors = json.loads(errors)
    if set(errors) - {'runtime_error'}:
        return 'runner_or_resource_failure'
    if (first + second > 0 and {row['legacy_reason'], row['additional_reason']} <= {'ok', 'wrong_answer', 'runtime_error'}):
        return 'eligible_partial'
    return 'other_incomplete'


def validate():
    design = json.loads((ROOT / 'design.json').read_bytes())
    assert design['purpose'] == 'training_collection' and design['model_generations_at_registration'] == 0
    assert design['official_final_accesses'] == 0 and design['optimizer_updates'] == 0
    assert (design['calls_per_input'],design['max_input_tokens'],design['max_output_tokens']) == (1,8192,512)
    assert design['source']['training_tasks'] == 57 and design['source']['distinct_training_families'] == 33
    assert design['source']['languages'] == dict.fromkeys(('python','javascript','cpp'),19)
    assert design['source']['additional_cases'] == 57 * 24 and design['source']['exact_prompt_matches'] == 0
    assert design['source']['same_language_reference_matches'] == 0
    assert sum(design['reference_admission']['by_language'].values()) == design['reference_admission']['admitted']
    assert design['reference_admission']['admitted'] + design['reference_admission']['excluded'] == 57
    for relative, checksum in design['upstream_workers_sha256'].items():
        assert hashlib.sha256((ROOT.parents[1]/relative).read_bytes()).hexdigest() == checksum
    for p in ROOT.glob('results/*/training-scores.csv'):
        with p.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        measured = json.loads((p.parent/'summary.json').read_bytes())
        seen = {m: {} for m in ('065','base')}
        for r in rows:
            assert r['outcome'] == disposition(r)
            slot = int(r['source_slot'])
            assert slot not in seen[r['model']] and 0 < int(r['input_tokens']) <= 8192
            seen[r['model']][slot] = r['outcome']
        eligible = {s for s, result in seen['065'].items() if result == 'eligible_partial'}
        assert len(seen['065']) == design['reference_admission']['admitted'] and set(seen['base']) == eligible
        assert measured['primary_outcomes'] == dict(Counter(seen['065'].values()))
        assert measured['conditional_teacher_outcomes'] == dict(Counter(seen['base'].values()))
        assert measured['verified_teacher_pairs'] == sum(v == 'complete' for v in seen['base'].values())
        assert measured['new_model_calls'] == len(rows) and measured['official_final_accesses'] == measured['optimizer_updates'] == 0


if __name__ == '__main__':
    validate()
    print('Verified the training-only collection rules and available native program outcomes.')
