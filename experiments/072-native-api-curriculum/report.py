"""Recompute the public CPU admission and each subsequent measured training or development result."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import check_native_module as checker


ROOT = Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def csv_rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def audit_admission(path):
    summary = load(path / 'summary.json')
    rows = csv_rows(path / 'modules.csv')
    accepted = [r for r in rows if r['admitted'] == '1']
    assert len(rows) == summary['screened_modules']
    assert {int(r['slot']) for r in rows} == set(range(1, len(rows) + 1))
    assert len(accepted) == summary['accepted_modules']
    assert summary['accepted_source_exercises'] <= len(accepted)
    assert all(3 <= int(r['reference_tests_passed']) and 0 < int(r['supervised_tokens']) <= 512
               and r['starter_verdict'] in ('completed', 'compile_error') and not r['exclusion_reason'] for r in accepted)
    assert Counter(r['exclusion_reason'] for r in rows if r['admitted'] == '0') == summary['exclusions']
    assert sum(int(r['reference_tests_passed']) for r in accepted) == summary['passed_native_tests']
    assert sum(int(r['partial_mutation']) for r in accepted) == summary['partial_mutation_controls']
    for r in accepted:
        if r['partial_mutation'] == '1':
            assert 0 < int(r['partial_mutation_tests_passed']) < int(r['reference_tests_passed'])
    for lang, values in summary['languages'].items():
        screened = [r for r in rows if r['language'] == lang]
        subset = [r for r in accepted if r['language'] == lang]
        assert values == {'screened': len(screened), 'admitted': len(subset),
                          'tests': sum(int(r['reference_tests_passed']) for r in subset),
                          'partial_controls': sum(int(r['partial_mutation']) for r in subset)}
    assert summary['final_test_accesses'] == summary['model_generations'] == summary['optimizer_updates'] == 0
    assert not summary['weights_public']
    with TemporaryDirectory() as tmp:
        sample = Path(tmp) / 'result.json'
        sample.write_text('{"numTotalTests":9}')
        assert checker.read_file(sample)['numTotalTests'] == 9
    smoke = load(path / 'cli-smoke.json')
    assert smoke['checker_sha256'] == digest(ROOT / 'check_native_module.py')
    assert {(v['language'],v['candidate'],v['exit_code']) for v in smoke['checks']} == {
        (lang, name, code) for lang in summary['languages'] for name, code in (('starter', 1), ('reference', 0))}
    assert all(v['passed'] == v['tests'] >= 3 for v in smoke['checks'] if v['candidate'] == 'reference')
    assert smoke['final_test_accesses'] == smoke['optimizer_updates'] == smoke['model_generations'] == 0
    return summary


def audit_registration(admission):
    registration = load(ROOT / 'training-registration.json')
    design = load(ROOT / 'design.json')
    assert registration['design_sha256'] == digest(ROOT / 'design.json')
    assert all(digest(ROOT.parents[1] / p) == h for p, h in registration['source_sha256'].items())
    assert registration['training_records'] == design['rows'] == design['native_modules'] + design['repository_episodes']
    assert registration['registered_updates'] * 4 == design['rows']
    assert design['native_modules'] == admission['accepted_modules'] and design['native_tests'] == admission['passed_native_tests']
    assert registration['prior_optimizer_updates'] == registration['final_test_accesses'] == 0
    assert design['function_calls'] == 1 and (design['max_input_tokens'], design['max_generated_tokens']) == (8192, 512)
    return registration


def audit_training(path, registration):
    summary, evidence, lineage = (load(path / n) for n in ('summary.json', 'training-evidence.json', 'source-review.json'))
    m = evidence['metrics']
    assert evidence['protocol_sha256'] == registration['protocol_sha256']
    assert evidence['integrity_sha256'] == lineage['training_integrity_sha256']
    assert summary['trainable_parameters'] == lineage['trainable_parameters'] == m['trainable_parameters']
    assert m['optimizer_steps'] == len(evidence['updates']) == registration['registered_updates'] == summary['optimizer_steps']
    assert m['action_records_consumed'] == len(evidence['records']) == registration['training_records']
    for key, column in (('input_tokens', 'tokens'), ('supervised_tokens', 'supervised_tokens')):
        assert sum(r[column] for r in evidence['records']) == registration[key] == m[key] == summary[key]
    assert summary['training_seconds'] == m['training_seconds'] > 0 and m['saved_reload_greedy_ids_equal']
    assert not evidence['weights_public'] and not lineage['weight_publication_approved']


def audit_changed_answers(path, rows):
    replay = load(path)
    scores = {(r['suite'], int(r['slot']), r['model']): r for r in rows}
    cases = {(suite, slot) for suite, slot, _ in scores if suite in ('initial', 'composed')}
    changed = {(suite, slot) for suite, slot in cases
               if scores[suite, slot, '065']['passed'] != scores[suite, slot, '072']['passed']}
    assert replay['screened_tasks'] == len(cases)
    assert {(r['suite'], r['slot']) for r in replay['changes']} == changed
    assert len(replay['changes']) == len(changed) and replay['native_rescores'] == 2 * len(changed)
    assert replay['new_generations'] == replay['optimizer_updates'] == replay['final_test_accesses'] == 0
    for change in replay['changes']:
        assert set(change['models']) == {'065', '072'}
        for model, observation in change['models'].items():
            row = scores[change['suite'], change['slot'], model]
            assert change['language'] == row['language'] and observation['reason'] == row['reason']
            assert observation['passed'] == bool(int(row['passed']))
            assert observation['output_tokens'] == int(row['output_tokens'])
            assert observation['passed_cases'] == int(row['passed_cases']) <= change['cases']


def margin_counts(values, tolerance):
    return {'positive': sum(v > tolerance for v in values),
            'tied': sum(abs(v) <= tolerance for v in values),
            'negative': sum(v < -tolerance for v in values), 'median': median(values)}


def audit_edit_scores(path):
    design = load(ROOT / 'native-edit-design.json')
    summary = load(path / 'summary.json')
    rows = csv_rows(path / 'margins.csv')
    assert len(rows) == design['pairs'] and [int(row['slot']) for row in rows] == list(range(1, len(rows) + 1))
    assert Counter(row['language'] for row in rows) == design['languages']
    assert all(0 < int(row['control_tests_passed']) < int(row['reference_tests']) for row in rows)
    assert sum(int(row['reference_tests']) for row in rows) == design['passed_reference_tests']
    assert sum(int(row['control_tests_passed']) for row in rows) == design['passed_control_tests']
    assert summary['forward_passes'] == design['forward_passes'] == 3 * len(rows)
    assert summary['new_generations'] == summary['optimizer_updates'] == summary['final_test_accesses'] == 0
    tolerance = design['absolute_tie_tolerance_nats']
    for model in design['model_order']:
        assert summary['by_model'][model] == margin_counts([float(row[model]) for row in rows], tolerance)
    differences = [float(row['072']) - float(row['065']) for row in rows]
    assert summary['delta_072_vs_065'] == margin_counts(differences, tolerance)
    assert summary['scoring_rule_sha256'] == digest(ROOT / 'native-edit-design.json')


def audit_development(path):
    summary = load(path / 'summary.json')
    rows = csv_rows(path / 'development.csv')
    sizes = {'initial': 6, 'composed': 12, 'independent': 9, 'fresh': 9}
    arms = ('base','065','072')
    data = {(r['suite'],int(r['slot']),r['model']):int(r['passed']) for r in rows}
    assert len(rows) == len(data) == 108
    assert set(data) == {(s,i,m) for s,n in sizes.items() for i in range(1,n+1) for m in arms}
    assert all(0 < int(r['output_tokens']) <= 512 and int(r['passed']) == int(r['reason'] == 'ok') for r in rows)
    for label, suites in [*((s,[s]) for s in sizes),('existing',['initial','composed','independent']),('all',list(sizes))]:
        ids = [(s,i) for s in suites for i in range(1,sizes[s]+1)]
        actual = {'tasks':len(ids), 'passed':{m:sum(data[s,i,m] for s,i in ids) for m in arms},
                  'gains_vs_065':sum(data[s,i,'072'] > data[s,i,'065'] for s,i in ids),
                  'regressions_vs_065':sum(data[s,i,'072'] < data[s,i,'065'] for s,i in ids)}
        assert actual == summary['panels'][label]
    old, separate = (summary['panels'][label]['passed'] for label in ('existing','fresh'))
    assert summary['function_gate_passed'] == (old['072'] > old['065'] and separate['072'] >= max(separate['base'],separate['065']))
    assert summary['new_model_calls'] == 36 and summary['final_test_accesses'] == 0
    replay = path / 'changed-answers.json'
    if replay.is_file():
        audit_changed_answers(replay, rows)


if __name__ == '__main__':
    entries = list(ROOT.glob('results/*/modules.csv'))
    assert len(entries) == 1
    admission = audit_admission(entries[0].parent)
    if (ROOT / 'training-registration.json').is_file():
        registration = audit_registration(admission)
        for entry in ROOT.glob('results/*/training-evidence.json'):
            audit_training(entry.parent, registration)
    for entry in ROOT.glob('results/*/development.csv'):
        audit_development(entry.parent)
    for entry in ROOT.glob('results/*/margins.csv'):
        audit_edit_scores(entry.parent)
    print('Verified native module admissions and available 072 training and development measurements.')
