"""Recompute the one changed training target and the equal-budget development scores."""
import csv
import json
from pathlib import Path


ROOT=Path(__file__).resolve().parent
CONTROL=ROOT.parent/'094-multilingual-repair-sft'
ARMS=('base','091','094','095')


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))


def validate():
    design=read(ROOT/'design.json')
    prior=read(CONTROL/'design.json')
    assert design['parent_checkpoint']==prior['parent_checkpoint'] and design['parent_adapter_sha256']==prior['parent_adapter_sha256']
    assert design['recipe']==prior['recipe'] and design['updates']==10 and design['total_records']==40
    assert design['collection_roles']==prior['collection_roles'] and design['optimizer_updates_at_registration']==0
    assert design['retention_intervention']['unique_parent_answers']==7 and design['retention_intervention']['occurrences']==10
    assert design['development']['function_gate']=={'existing':17,'fresh':7}
    assert design['development']['max_input_tokens']==8192 and design['development']['max_output_tokens']==512
    assert design['official_final_accesses']==0 and design['weights_public'] is False
    registration=ROOT/'training-registration.json'
    if registration.exists():
        before,after=read(CONTROL/registration.name),read(registration)
        for k in ('registered_updates','training_records'):
            assert before[k]==after[k]
        base,new=before['tokens_by_label_mode'],after['tokens_by_label_mode']
        delta=new['retain']-base['retain']
        assert (base['retain'],new['retain'])==(1229,1820)
        assert all(base[g]==new[g] for g in ('whole','edit','action'))
        assert after['input_tokens']==before['input_tokens']+delta and after['supervised_tokens']==before['supervised_tokens']+delta
    for p in ROOT.glob('results/*/training-evidence.json'):
        proof=read(p)
        sample=rows(p.parent/'records.csv')
        assert len(proof['updates'])==10 and [r['label_mode'] for r in sample]==['whole','edit','retain','action']*10
        comparison,=CONTROL.glob('results/*/records.csv')
        for a,b in zip(sample,rows(comparison),strict=True):
            if a['label_mode']!='retain':
                assert all(a[k]==b[k] for k in ('record','update','tokens','supervised_tokens','record_group_kind','label_mode'))
        summary=read(p.parent/'summary.json')
        assert summary['input_tokens']==34311 and summary['independent_restore'] and summary['saved_reload_greedy_ids_equal']
        assert summary['trainable_parameters']==58363904 and summary['restored_tensors']==992 and not summary['official_final_accesses']
    for p in ROOT.glob('results/*/paired-scores.csv'):
        scores=rows(p)
        table={(r['suite'],r['slot'],r['model']):r for r in scores}
        tasks={(s,i) for s,i,_ in table}
        assert len(table)==len(scores)==192 and len(tasks)==48 and set(table)=={(s,i,a) for s,i in tasks for a in ARMS}
        summary=read(p.parent/'summary.json')
        for name,n in [('existing',27),('fresh',9),('transfer',12)]:
            test={(s,i) for s,i in tasks if (s if s in ('fresh','transfer') else 'existing')==name}
            assert len(test)==n
            for k in test:
                assert len({tuple(table[(*k,a)][v] for v in ('input_tokens','condition','cases','language')) for a in ARMS})==1
            correct={a:{k for k in test if table[(*k,a)]['passed']=='True' and table[(*k,a)]['native_replay_agrees']=='True'} for a in ARMS}
            assert summary['passed'][name]=={a:len(v) for a,v in correct.items()}
            assert summary['candidate_vs'][name]=={a:{'gains':len(correct['095']-correct[a]),'regressions':len(correct[a]-correct['095'])} for a in ARMS[:-1]}
        assert summary['function_gate_passed']==all(summary['passed'][g]['095']>=n for g,n in design['development']['function_gate'].items())
        assert summary['new_model_calls']==48 and summary['new_native_replays']==96 and summary['official_final_accesses']==0
    for p in ROOT.glob('results/*/paired-retention.csv'):
        programs=rows(p)
        assert [(int(r['slot']),r['role']) for r in programs]==[(r['slot'],r['role']) for r in design['collection_roles']]
        summary=read(p.parent/'summary.json')
        for role in ('repair','retention','reserved'):
            cohort=[r for r in programs if r['role']==role]
            for name in ('091','094','095'):
                for r in cohort:
                    complete=int(r[name+'_passing_cases'])==int(r['cases'])
                    stable=r[name+'_replay_agrees']=='True'
                    assert (r[name+'_passed']=='True')==(complete and stable)
                assert sum(r[name+'_passed']=='True' for r in cohort)==summary['passed'][role][name]
        assert summary['new_model_calls']==20 and summary['new_native_replays']==40 and summary['official_final_accesses']==0


if __name__=='__main__':
    validate()
    print('Verified the controlled retention training and measured development reports.')
