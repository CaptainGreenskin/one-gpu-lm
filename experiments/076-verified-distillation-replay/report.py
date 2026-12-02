"""Recompute the training-label selection and the protected development comparison."""
import csv
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MODES = ('direct', 'low')
MODE_ORDER_SALT = 'one-gpu-lm/076/v1/'
SUITES = {'initial':6, 'composed':12, 'independent':9, 'fresh':9}


def choose_mode(slot, available):
    """One verified label per question, with a deterministic tie break independent of the results."""
    if slot < 1 or not set(available) <= set(MODES):
        raise ValueError('Unknown task or teacher mode')
    if not available:
        return None
    bit = sha256((MODE_ORDER_SALT + str(slot)).encode()).digest()[0] % 2
    first = MODES[bit]
    return first if first in available else MODES[1-bit]


def labels_from_scores(rows):
    grouped = defaultdict(dict)
    for r in rows:
        slot, mode = int(r['task_index']), r['mode']
        flag = str(r['fits_and_replayed'])
        if mode not in MODES or mode in grouped[slot] or flag not in ('True','False'):
            raise ValueError('Invalid teacher record')
        grouped[slot][mode] = flag == 'True'
    selected = {}
    if set(grouped) != set(range(1,30)):
        raise ValueError('Expected all enrolled teacher tasks')
    for slot, modes in grouped.items():
        if set(modes) != set(MODES):
            raise ValueError('Missing teacher comparison')
        winner = choose_mode(slot,{m for m, passed in modes.items() if passed})
        if winner is not None:
            selected[slot] = winner
    return selected


def development(rows, rules):
    models = ('base','065','076')
    solved = {m:set() for m in models}
    seen = set()
    for row in rows:
        suite, slot, model = row['suite'], int(row['slot']), row['model']
        key = (suite, slot, model)
        if (model not in models or suite not in SUITES or not 1 <= slot <= SUITES[suite] or key in seen
                or not 0 < int(row['output_tokens']) <= rules['max_new_tokens']):
            raise ValueError('Invalid function comparison')
        passed = int(row['passed'])
        if passed != int(row['reason']=='ok'):
            raise ValueError('Native verdict differs from the reported score')
        if passed:
            solved[model].add((suite,slot))
        seen.add(key)
    if len(seen) != sum(SUITES.values()) * len(models):
        raise ValueError('Every model must have a verdict on all 36 tasks')
    panels = {}
    for name, suites in [*((s,[s]) for s in SUITES), ('existing',list(SUITES)[:3]), ('all',list(SUITES))]:
        cohort = {(s,i) for s in suites for i in range(1,SUITES[s]+1)}
        correct = {m:solved[m] & cohort for m in models}
        panels[name] = {'tasks':len(cohort),'passed':{m:len(hits) for m,hits in correct.items()},
                        'gains_vs_065':len(correct['076']-correct['065']),
                        'regressions_vs_065':len(correct['065']-correct['076'])}
    return panels, (panels['existing']['passed']['076'] >= rules['minimum_existing_passed']
                    and panels['fresh']['passed']['076'] >= rules['minimum_separate_passed'])


def load_rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def main():
    design = json.loads((ROOT/'preregistration.json').read_bytes())
    rules = design['development']
    assert design['teacher_mode_tie_salt'] == MODE_ORDER_SALT
    assert (rules['existing_functions'],rules['minimum_existing_passed']) == (27,17)
    assert (rules['separate_functions'],rules['minimum_separate_passed']) == (9,7)
    assert rules['per_task_requests_per_model'] == 1 and rules['max_new_tokens'] == 512
    assert design['official_final_accesses'] == design['optimizer_updates_at_preregistration'] == 0
    checks = load_rows(ROOT/'replayed-programs.csv')
    assert len(checks) == design['retained_programs'] == len({r['slot'] for r in checks})
    assert dict(Counter(r['language'] for r in checks)) == design['retained_languages']
    assert sum(int(r['native_tests']) for r in checks) == design['native_tests_reexecuted']
    assert all(int(r['native_tests']) == int(r['passed']) > 0 and 0<int(r['response_tokens'])<512 for r in checks)
    freeze = ROOT/'training-registration.json'
    if freeze.exists():
        receipt = json.loads(freeze.read_bytes())
        repo = ROOT.parents[1]
        teacher_scores = repo/receipt['teacher_scores_path']
        assert sha256(teacher_scores.read_bytes()).hexdigest() == receipt['teacher_scores_sha256']
        selected = labels_from_scores(load_rows(teacher_scores))
        assert len(selected) == receipt['teacher_programs']
        assert dict(Counter(selected.values())) == receipt['selected_modes']
        assert receipt['training_records'] == len(selected)+len(checks)+receipt['repository_actions']
        assert receipt['training_records'] == 4*receipt['registered_updates']
    for path in ROOT.glob('results/*/development.csv'):
        summary = json.loads((path.parent/'summary.json').read_bytes())
        panels, gate = development(load_rows(path),rules)
        assert summary['panels'] == panels and summary['function_gate_passed'] == gate
        assert summary['new_model_calls'] == 36 and summary['final_test_accesses'] == 0
    print('Verified independently rerun parent programs, registered rules and available measured results.')


if __name__=='__main__':
    main()
