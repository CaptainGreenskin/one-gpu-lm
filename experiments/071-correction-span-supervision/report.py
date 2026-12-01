"""Verify matched training labels and recompute the anonymous supervision comparison."""

import csv
from hashlib import sha256
import importlib.util
import json
import math
from pathlib import Path


ROOT=Path(__file__).resolve().parent


def load(path):
    return json.loads(path.read_bytes())


def registration():
    design,pins=load(ROOT/'design.json'),load(ROOT/'training-registration.json')
    assert pins['design_sha256']==sha256((ROOT/'design.json').read_bytes()).hexdigest()
    for p,v in pins['source_sha256'].items():
        assert sha256((ROOT.parents[1]/p).read_bytes()).hexdigest()==v
    assert pins['previous_optimizer_updates']==0 and not pins['weights_public'] and not pins['final_test_opened']
    assert design['conditions']==['whole','span'] and design['primary_condition']=='span'
    assert design['transfer']['tasks']==sum(design['transfer']['languages'].values())==12
    assert design['transfer']['native_assertions']==77 and design['transfer']['normalized_prompt_matches']==0
    assert design['calls_per_function_per_arm']==1 and design['max_generated_tokens']==512 and design['max_input_tokens']==8192
    arms=pins['conditions']
    a,b=arms['whole'],arms['span']
    assert a['inputs_sha256']==b['inputs_sha256'] and a['input_tokens']==b['input_tokens']>0
    assert a['labels_sha256']!=b['labels_sha256'] and a['protocol_sha256']!=b['protocol_sha256']
    assert a['supervised_tokens']-a['function_supervised_tokens']==b['supervised_tokens']-b['function_supervised_tokens']>0
    for m,v in arms.items():
        assert v['registered_updates']==6 and v['training_records']==24
        assert v['function_supervised_tokens']==design['function_supervised_tokens'][m]
    assert design['function_supervised_tokens']=={'whole':1325,'span':297}
    spec=importlib.util.spec_from_file_location('span_training_definition',ROOT/'train.py')
    trainer=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    # Distinguish replacing a token, inserting, deleting and a deletion immediately before EOS.
    for pos,neg,expected in [([1,2,99],[1,3,99],(1,3)),([1,8,2,99],[1,2,99],(1,3)),
                             ([1,2,99],[1,8,2,99],(1,2)),([99],[7,99],(0,1)),([7,7,99],[7,99],(1,3))]:
        assert trainer.correction_span(pos,neg)==expected
    return design,arms


def training(folder,pins):
    obs={m:load(folder/(m+'-training.json')) for m in ('whole','span')}
    sources=load(folder/'source-review.json')
    assert sources['inherited_notices']==128 and sources['reviewed_sources']==14 and sources['inherited_records']==499
    assert sources['notice_inventory_verified'] and not sources['approved_for_weight_publication']
    out={}
    for m,r in obs.items():
        p=pins[m];metrics=r['metrics'];records=r['records']
        assert r['protocol_sha256']==p['protocol_sha256']
        audit=sources['conditions'][m]
        assert audit['restored'] and r['integrity_sha256']==audit['training_integrity_sha256'] and audit['tensors']==992
        assert metrics['trainable_parameters']==audit['parameters']==58_363_904 and audit['cumulative_source_records']==523
        assert metrics['optimizer_steps']==len(r['updates'])==p['registered_updates']
        assert metrics['action_records_consumed']==len(records)==p['training_records']
        assert sum(t['tokens'] for t in records)==metrics['input_tokens']==p['input_tokens']
        assert sum(t['supervised_tokens'] for t in records)==metrics['supervised_tokens']==p['supervised_tokens']
        assert metrics['saved_reload_greedy_ids_equal'] and all(math.isfinite(t['loss']) for t in records)
        assert [t['record'] for t in records]==list(range(1,25)) and all(t['update']==i//4+1 for i,t in enumerate(records))
        assert all(u['step']==i+1 and math.isfinite(u['grad_norm']) for i,u in enumerate(r['updates']))
        assert not r['weights_public'] and not r['final_test_opened']
        out[m]={k:metrics[k] for k in ('input_tokens','supervised_tokens','optimizer_steps','training_seconds','peak_reserved_bytes')}
    pairs=zip(obs['whole']['records'],obs['span']['records'])
    for a,b in pairs:
        assert all(a[k]==b[k] for k in ('record','update','tokens','record_group_kind'))
        if a['record_group_kind']=='standalone_function_code':
            assert 0 < b['supervised_tokens'] < a['supervised_tokens']
        else:
            assert b['supervised_tokens']==a['supervised_tokens']
    return {'conditions':out,'total_updates':12,'final_test_accesses':0,'weights_public':False}


def transfer(folder,design):
    with (folder/'transfer.csv').open(newline='') as f:
        rows=list(csv.DictReader(f))
    grouped={(r['arm'],int(r['slot'])):r for r in rows}
    arms=design['transfer_arms']
    assert len(rows)==len(grouped)==48 and set(grouped)=={(m,i) for m in arms for i in range(1,13)}
    summary={}
    for m in arms:
        selected=[grouped[m,i] for i in range(1,13)]
        assert sum(int(r['cases']) for r in selected)==design['transfer']['native_assertions']
        assert all(0<=int(r['passed_cases'])<=int(r['cases']) and 0<int(r['generated_tokens'])<=512
                   and int(r['solved'])==int(int(r['passed_cases'])==int(r['cases'])) for r in selected)
        for i,r in enumerate(selected,1):
            assert all(r[k]==grouped['base',i][k] for k in ('slot','language','cases'))
        sol=[int(r['solved']) for r in selected];parent=[int(grouped['065',i]['solved']) for i in range(1,13)]
        summary[m]={'solved':sum(sol),'passed_cases':sum(int(r['passed_cases']) for r in selected),
                    'gains_vs_065':sum(bool(x and not y) for x,y in zip(sol,parent)),
                    'regressions_vs_065':sum(bool(y and not x) for x,y in zip(sol,parent))}
    return {'tasks':12,'native_assertions':77,'arms':summary,'new_generations':48,'primary_condition':'span',
            'final_test_accesses':0,'weights_public':False}


def development(folder):
    with (folder/'development.csv').open(newline='') as f:
        rows=list(csv.DictReader(f))
    sizes={'initial':6,'composed':12,'independent':9,'fresh':9}
    arms=('base','065','071')
    data={(r['suite'],int(r['slot']),r['model']):int(r['passed']) for r in rows}
    assert len(rows)==len(data)==108 and set(data)=={(s,i,m) for s,n in sizes.items() for i in range(1,n+1) for m in arms}
    assert all(0<int(r['output_tokens'])<=512 and int(r['passed'])==int(r['reason']=='ok') for r in rows)
    panels={}
    for label,suites in [*((s,[s]) for s in sizes),('existing',['initial','composed','independent']),('all',list(sizes))]:
        keys=[(s,i) for s in suites for i in range(1,sizes[s]+1)]
        panels[label]={'tasks':len(keys),'passed':{m:sum(data[s,i,m] for s,i in keys) for m in arms},
                       'gains_vs_065':sum(data[s,i,'071']>data[s,i,'065'] for s,i in keys),
                       'regressions_vs_065':sum(data[s,i,'071']<data[s,i,'065'] for s,i in keys)}
    a,b=panels['existing']['passed'],panels['fresh']['passed']
    return {'panels':panels,'function_gate_passed':a['071']>a['065'] and b['071']>=max(b['base'],b['065']),
            'primary_condition':'span','final_test_accesses':0,'weights_public':False}


if __name__=='__main__':
    design,arms=registration()
    for entry in sorted(ROOT.glob('results/*/whole-training.json')):
        assert training(entry.parent,arms)==load(entry.with_name('summary.json'))
    for entry in sorted(ROOT.glob('results/*/transfer.csv')):
        assert transfer(entry.parent,design)==load(entry.with_name('summary.json'))
    for entry in sorted(ROOT.glob('results/*/development.csv')):
        assert development(entry.parent)==load(entry.with_name('summary.json'))
    print('Verified the matched conditions and available 071 results.')
