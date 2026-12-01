"""Recompute the registered duration comparison from public numerical receipts."""

import csv
from collections import Counter
from hashlib import sha256
import json
import math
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
    shape={}
    for r in rows:
        k=r['split'],int(r['slot'])
        assert shape.setdefault(k,(r['language'],int(r['cases'])))==(r['language'],int(r['cases']))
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


def heldout(folder):
    with (folder/'development.csv').open(newline='') as stream:
        rows=list(csv.DictReader(stream))
    sizes={'initial':6,'composed':12,'independent':9,'fresh':9}
    arms=('base','065','070')
    scores={(r['suite'],int(r['slot']),r['model']):int(r['passed']) for r in rows}
    assert len(rows)==len(scores) and set(scores)=={(s,i,m) for s,n in sizes.items() for i in range(1,n+1) for m in arms}
    assert all(v in (0,1) for v in scores.values())
    assert all(0<int(r['output_tokens'])<=512 and (r['reason']=='ok')==bool(int(r['passed'])) for r in rows)
    panels={}
    for name,parts in [*[(s,[s]) for s in sizes],('existing',['initial','composed','independent']),('all',list(sizes))]:
        keys=[(s,i) for s in parts for i in range(1,sizes[s]+1)]
        totals={arm:sum(scores[s,i,arm] for s,i in keys) for arm in arms}
        panels[name]={'tasks':len(keys),'passed':totals,
                      'gains_vs_065':sum(scores[s,i,'070'] and not scores[s,i,'065'] for s,i in keys),
                      'regressions_vs_065':sum(scores[s,i,'065'] and not scores[s,i,'070'] for s,i in keys)}
    old,new=panels['existing']['passed'],panels['fresh']['passed']
    return {'panels':panels,'function_gate_passed':old['070']>old['065'] and new['070']>=max(new['base'],new['065']),
            'final_test_accesses':0,'weights_public':False}


def training(folder,design,registered):
    lineage=read(folder/'source-review.json')
    assert lineage['notice_inventory_verified'] and not lineage['approved_for_weight_publication']
    assert lineage['base_revision']==design['base_revision'] and not lineage['weights_public']
    assert lineage['reviewed_sources'] > 0 and lineage['inherited_source_records'] > 0
    arms={}
    for epoch in design['epochs']:
        v=read(folder/f'epoch-{epoch}-training.json')
        pin=registered['arms'][str(epoch)]
        restore=lineage['arms'][str(epoch)]
        m,rows,updates=v['metrics'],v['records'],v['updates']
        assert v['protocol_sha256']==pin['protocol_sha256']==restore['protocol_sha256']
        assert v['integrity_sha256']==restore['training_integrity_sha256'] and restore['restored']
        assert m['trainable_parameters']==restore['parameters'] and m['saved_reload_greedy_ids_equal']
        assert m['frozen_files_unchanged'] and m['frozen_gradients_absent'] and m['all_selected_records_consumed']
        assert len(rows)==m['action_records_consumed']==pin['training_records']==restore['records']
        assert restore['cumulative_source_records'] == lineage['inherited_source_records'] + len(rows)
        assert restore['known_pattern_findings'] and not any(restore['known_pattern_findings'].values())
        assert len(updates)==m['optimizer_steps']==pin['registered_updates']
        assert [i['record'] for i in rows]==list(range(1,len(rows)+1))
        assert [i['step'] for i in updates]==list(range(1,len(updates)+1))
        assert sum(i['tokens'] for i in rows)==m['input_tokens']==pin['input_tokens']
        assert sum(i['supervised_tokens'] for i in rows)==m['supervised_tokens']==pin['supervised_tokens']
        assert all(math.isfinite(i['loss']) and i['update']==1+n//4 for n,i in enumerate(rows))
        assert all(math.isfinite(i['grad_norm']) and i['records']==4 for i in updates)
        assert not v['final_test_opened'] and not v['weights_public']
        arms[str(epoch)]={'optimizer_updates':len(updates),'records':len(rows),'supervised_tokens':m['supervised_tokens'],
            'training_seconds':m['training_seconds'],'peak_reserved_bytes':m['peak_reserved_bytes']}
    return {'arms':arms,'total_optimizer_updates':sum(v['optimizer_updates'] for v in arms.values()),
            'total_training_seconds':sum(v['training_seconds'] for v in arms.values()),
            'final_test_accesses':0,'weights_public':False}


def common_prefix_variation(folder, epochs):
    longest = max(epochs)
    reference = read(folder/f'epoch-{longest}-training.json')['records']
    result = {}
    identity = ('record', 'update', 'tokens', 'supervised_tokens', 'record_group_kind')
    for epoch in epochs:
        if epoch == longest:
            continue
        records = read(folder/f'epoch-{epoch}-training.json')['records']
        assert 0 < len(records) < len(reference)
        differences = []
        for actual, expected in zip(records, reference[:len(records)]):
            assert all(actual[k] == expected[k] for k in identity)
            differences.append(abs(actual['loss'] - expected['loss']))
        result[str(epoch)] = {'paired_records': len(records), 'max_abs_record_loss_difference': max(differences)}
    return result


if __name__ == '__main__':
    design, registered = registration()
    for path in sorted(ROOT.glob('results/*/source-review.json')):
        assert training(path.parent,design,registered)==read(path.with_name('summary.json'))
        assert common_prefix_variation(path.parent,design['epochs'])==read(path.with_name('common-prefix.json'))
        assert path.with_name('training.png').is_file()
    for path in sorted(ROOT.glob('results/*/matched.csv')):
        assert comparison(path.parent,design) == read(path.with_name('summary.json'))
        assert path.with_name('epoch-curves.png').is_file()
    for path in sorted(ROOT.glob('results/*/development.csv')):
        assert heldout(path.parent)==read(path.with_name('summary.json'))
        assert path.with_name('development.png').is_file()
    print('Verified the registered epoch comparison and available results.')
