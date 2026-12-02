"""Check a same-budget local-teacher comparison and summarize fully tested student labels."""
import csv
from hashlib import sha256
import json
from pathlib import Path


MODES = ('direct', 'low')
COHORTS = ('unrepaired', 'new_sources')


def flag(x):
    if x in (True, 'True'): return True
    if x in (False, 'False'): return False
    raise ValueError('Boolean field required')


def summarize(rows, design):
    pairs = {}
    for row in rows:
        slot, mode, cohort = int(row['task_index']), row['mode'], row['cohort']
        if (slot, mode) in pairs or mode not in MODES or cohort not in COHORTS:
            raise ValueError('Unexpected or duplicate treatment')
        output = int(row['output_tokens'])
        parts = [int(row[k]) for k in ('thought_tokens', 'final_action_tokens', 'unclassified_tokens')]
        if any(n < 0 for n in parts) or sum(parts) != output or not 0 < output <= design['maximum_teacher_tokens']:
            raise ValueError('Wrong physical generation budget or token accounting')
        if not 0 < int(row['input_tokens']) <= design['maximum_input_tokens'] or float(row['generation_seconds']) <= 0:
            raise ValueError('Invalid observed input or time')
        if flag(row['fits_and_replayed']) and not (
            flag(row['valid_boundary']) and flag(row['native_pass']) and not flag(row['hit_generation_limit'])
            and 0 < int(row['student_label_tokens']) <= design['maximum_student_tokens']
        ):
            raise ValueError('An accepted label has not met all training requirements')
        pairs[slot, mode] = row
    slots = range(1, design['paired_training_tasks'] + 1)
    if set(pairs) != {(i, m) for i in slots for m in MODES}:
        raise ValueError('Both modes must finish on every enrolled training input')
    for i in slots:
        if any(pairs[i, 'direct'][k] != pairs[i, 'low'][k] for k in ('cohort', 'language')):
            raise ValueError('The paired tasks differ')
    result = {}
    for cohort in COHORTS:
        use = [i for i in slots if pairs[i,'direct']['cohort'] == cohort]
        if len(use) != design['cohorts'][cohort]: raise ValueError('Invalid source coverage')
        modes = {}
        for m in MODES:
            subset = [pairs[i,m] for i in use]
            modes[m] = {
                'native_passes': sum(flag(r['native_pass']) for r in subset),
                'admissible_labels': sum(flag(r['fits_and_replayed']) for r in subset),
                'output_tokens': sum(int(r['output_tokens']) for r in subset),
                'thought_tokens': sum(int(r['thought_tokens']) for r in subset),
                'generation_seconds': sum(float(r['generation_seconds']) for r in subset),
                'length_limit_hits': sum(flag(r['hit_generation_limit']) for r in subset),
                'invalid_action_boundaries': sum(not flag(r['valid_boundary']) for r in subset),
            }
        admitted = {m: {i for i in use if flag(pairs[i,m]['fits_and_replayed'])} for m in MODES}
        result[cohort] = {
            'tasks': len(use), 'modes': modes,
            'both': len(admitted['direct'] & admitted['low']),
            'low_only': len(admitted['low'] - admitted['direct']),
            'direct_only': len(admitted['direct'] - admitted['low']),
            'neither': len(set(use) - admitted['low'] - admitted['direct']),
        }
    return result


def main():
    root = Path(__file__).resolve().parent
    design = json.loads((root/'design.json').read_bytes())
    assert set(design['cohorts']) == set(COHORTS) and sum(design['cohorts'].values()) == design['paired_training_tasks']
    assert design['physical_requests'] == 2 * design['paired_training_tasks']
    assert design['maximum_teacher_tokens'] == 2048 and design['maximum_student_tokens'] == 512
    assert design['prior_074_development']['function_gate_passed'] is False
    assert design['model_generations_at_registration'] == design['optimizer_updates'] == design['official_final_accesses'] == 0
    for name, expected in design['published_worker_sha256'].items():
        assert sha256((root/name).read_bytes()).hexdigest() == expected
    for path in root.glob('results/*/teacher-scores.csv'):
        with path.open(newline='') as f: rows = list(csv.DictReader(f))
        summary = json.loads((path.parent/'summary.json').read_bytes())
        assert summarize(rows, design) == summary['cohorts']
        assert len(rows) == summary['physical_requests'] == design['physical_requests']
        assert summary['optimizer_updates'] == summary['official_final_accesses'] == 0
    print('Verified the teacher design and all published paired native scores.')


if __name__ == '__main__':
    main()
