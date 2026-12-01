"""Recompute the registered duration comparison from public numerical receipts."""

import csv
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ARMS = ('e1', 'e2', 'e4')


def read(path):
    return json.loads(path.read_bytes())


def registration():
    design = read(ROOT/'design.json')
    assert design['epochs'] == [1,2,4]
    assert design['functions_per_epoch'] + design['repository_actions_per_epoch'] == design['records_per_epoch']
    assert design['records_per_epoch'] == design['updates_per_epoch'] * design['recipe']['records_per_update']
    assert design['calibration']['tasks'] == sum(design['calibration']['languages'].values())
    assert design['calls_per_function_per_arm'] == 1 and design['decode'] == 'greedy'
    pins = read(ROOT/'training-registration.json')
    assert pins['previous_optimizer_updates'] == 0 and not pins['final_test_opened'] and not pins['weights_public']
    assert pins['design_sha256'] == sha256((ROOT/'design.json').read_bytes()).hexdigest()
    for filename, expected in pins['source_sha256'].items():
        assert sha256((ROOT.parent.parent/filename).read_bytes()).hexdigest() == expected
    for epoch in design['epochs']:
        arm = pins['arms'][str(epoch)]
        assert arm['epochs'] == epoch and arm['training_records'] == epoch * design['records_per_epoch']
        assert arm['registered_updates'] == epoch * design['updates_per_epoch']
        for key in ('input_tokens','supervised_tokens'):
            assert arm[key] == epoch * pins['arms']['1'][key] > 0
    return design, pins


def comparison(folder, design):
    with (folder/'matched.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    expected = {(split, arm, i) for split in ('training_fit','calibration') for arm in design[split]['arms']
                for i in range(1,design[split]['tasks']+1)}
    assert {(r['split'],r['arm'],int(r['slot'])) for r in rows} == expected and len(rows) == len(expected)
    summary = {}
    for split in ('training_fit','calibration'):
        panel = {}
        for arm in design[split]['arms']:
            group = [r for r in rows if (r['split'],r['arm'])==(split,arm)]
            assert all(0 <= int(r['passed_cases']) <= int(r['cases']) and int(r['solved']) ==
                       int(int(r['passed_cases'])==int(r['cases'])) and
                       0 < int(r['output_tokens']) <= design['max_generated_tokens'] for r in group)
            assert sum(int(r['cases']) for r in group) == design[split]['native_assertions']
            panel[arm] = {'solved':sum(int(r['solved']) for r in group),
                          'passing_assertions':sum(int(r['passed_cases']) for r in group),
                          'at_token_cap':sum(int(r['output_tokens'])==design['max_generated_tokens'] for r in group),
                          'outcomes':dict(sorted(Counter(r['reason'] for r in group).items()))}
        summary[split] = panel
    cal = summary['calibration']
    winner = max(ARMS,key=lambda arm:(cal[arm]['solved'],cal[arm]['passing_assertions'],-int(arm[1:])))
    return dict(summary, selected_epochs=int(winner[1:]), final_test_accesses=0, weights_public=False)


if __name__ == '__main__':
    design, registered = registration()
    for path in sorted(ROOT.glob('results/*/matched.csv')):
        assert comparison(path.parent,design) == read(path.with_name('summary.json'))
        assert path.with_name('epoch-curves.png').is_file()
    print('Verified the registered epoch comparison and available results.')
