"""Recalculate the frozen training mix, model recovery and matched development decisions."""
import csv
import hashlib
import json
import runpy
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
ARMS = ('base','065','091','094')
SIZES = {'existing':27,'fresh':9,'transfer':12}


def read(path):
    return json.loads(path.read_bytes())


def records(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def parts(suite):
    return suite if suite in ('fresh','transfer') else 'existing'


def fit_summary(rows):
    result = {}
    for role in ('repair','retention','reserved'):
        cohort = [r for r in rows if r['role']==role]
        before = {int(r['slot']) for r in cohort if str(r['parent_full'])=='True'}
        after = {int(r['slot']) for r in cohort if str(r['candidate_full'])=='True'}
        result[role] = {'tasks':len(cohort),'parent_full':len(before),'candidate_full':len(after),
                        'gains':len(after-before),'regressions':len(before-after)}
    return result


def validate():
    design = read(ROOT/'design.json')
    assert design['parent_checkpoint']=='091-original-prompt-distillation'
    assert design['updates']==10 and design['total_records']==40 and design['epochs']==1
    assert Counter(r['role'] for r in design['collection_roles'])=={'repair':10,'retention':7,'reserved':3}
    assert design['training_examples']=={'repairs':10,'retention':7,'repository_actions':10}
    assert design['development']['function_gate']=={'existing':17,'fresh':7}
    assert design['official_final_accesses']==design['optimizer_updates_at_registration']==0
    assert design['recipe']['records_per_update']==4 and design['development']['calls_per_function']==1
    assert design['development']['max_input_tokens']==8192 and design['development']['max_output_tokens']==512
    for p,h in design['reused_code_sha256'].items():
        assert hashlib.sha256((ROOT.parents[1]/p).read_bytes()).hexdigest()==h
    reg = ROOT/'training-registration.json'
    if reg.exists():
        r=read(reg)
        assert r['registered_updates']==10 and r['training_records']==40 and r['official_final_accesses']==0
        assert set(r['tokens_by_label_mode'])=={'whole','edit','retain','action'}
        assert 0 < r['tokens_by_label_mode']['edit'] <= r['tokens_by_label_mode']['whole']
    for p in ROOT.glob('results/*/training-evidence.json'):
        result=read(p)
        rows=records(p.parent/'records.csv')
        assert len(result['updates'])==10 and [r['label_mode'] for r in rows]==['whole','edit','retain','action']*10
        assert all(int(r['supervised_tokens'])>0 for r in rows)
        assert all(int(rows[i]['supervised_tokens'])>=int(rows[i+1]['supervised_tokens']) for i in range(0,40,4))
        summary=read(p.parent/'summary.json')
        assert summary['independent_restore'] and summary['restored_tensors']==992 and summary['trainable_parameters']==58_363_904
        assert result['metrics']['saved_reload_greedy_ids_equal'] and not summary['official_final_accesses']
    handoff=ROOT/'function-development.json'
    if handoff.exists():
        h=read(handoff)
        assert h['requests']=={'094':48} and h['restored_controls']==144
        assert h['matched_control_rows_sha256']==design['development']['controls_panel_sha256']
    for p in ROOT.glob('results/*/paired-scores.csv'):
        rows=records(p)
        scores={(r['suite'],r['slot'],r['model']):r for r in rows}
        tasks={(s,i) for s,i,m in scores}
        assert len(tasks)==48 and len(scores)==len(rows)==192 and set(scores)=={(s,i,m) for s,i in tasks for m in ARMS}
        summary=read(p.parent/'summary.json')
        for g,n in SIZES.items():
            group={(s,i) for s,i in tasks if parts(s)==g}
            assert len(group)==n
            for s,i in group:
                assert len({tuple(scores[s,i,m][k] for k in ('language','cases','input_tokens')) for m in ARMS})==1
            passed={m:{(s,i) for s,i in group if scores[s,i,m]['passed']=='True' and scores[s,i,m]['native_replay_agrees']=='True'} for m in ARMS}
            assert summary['passed'][g]=={m:len(v) for m,v in passed.items()}
            assert summary['candidate_vs'][g]=={m:{'gains':len(passed['094']-passed[m]),'regressions':len(passed[m]-passed['094'])} for m in ARMS[:-1]}
        assert summary['function_gate_passed']==all(summary['passed'][g]['094']>=n for g,n in design['development']['function_gate'].items())
        assert summary['new_model_calls']==48 and summary['new_native_replays']==96 and summary['official_final_accesses']==0
    for p in ROOT.glob('results/*/paired-programs.csv'):
        rows=records(p)
        assert len(rows)==20 and [(int(r['slot']),r['role']) for r in rows]==[(r['slot'],r['role']) for r in design['collection_roles']]
        for r in rows:
            assert 0<int(r['input_tokens'])<=8192 and 0<=int(r['candidate_output_tokens'])<=512
            for name in ('parent','candidate'):
                stable=r[name+'_replay_agrees']=='True'
                assert (r[name+'_full']=='True')==(stable and int(r[name+'_cases_passed'])==int(r['total_cases']))
        summary=read(p.parent/'summary.json')
        assert summary['groups']==fit_summary(rows)
        assert summary['groups']['reserved']['parent_full']==3
        assert summary['new_model_calls']==20 and summary['official_final_accesses']==summary['optimizer_updates']==0

    for p in ROOT.glob('results/*/checkpoint-history.md'):
        render = runpy.run_path(str(ROOT/'checkpoint_history.py'))['render']
        assert render(ROOT.parents[1]) == p.read_text(encoding='utf-8')

    for p in ROOT.glob('results/*/paired-programs-extra.csv'):
        rows = records(p)
        spec = read(ROOT/'new-training-inputs.json')
        summary = read(p.parent/'summary.json')
        assert [int(r['slot']) for r in rows] == spec['training_slots']
        assert sum(int(r['original_cases']) for r in rows) == summary['original_inputs'] == 280
        assert len(rows) == 10 and all(int(r['additional_cases']) == 24 for r in rows)
        assert summary['additional_inputs'] == 240 and summary['candidate_scheduled_case_evaluations'] == 1040
        for arm in ('091','094','assisted'):
            totals = {'original':0, 'additional':0, 'full':0}
            for row in rows:
                whole = True
                for group in ('original','additional'):
                    count, size = int(row[arm+'_'+group]), int(row[group+'_cases'])
                    assert 0 <= count <= size
                    totals[group] += count
                    whole = whole and count == size
                assert (row[arm+'_full'] == 'True') == whole
                totals['full'] += int(whole)
            assert totals == summary['outcomes'][arm]
        assert summary['new_model_calls'] == summary['optimizer_updates'] == summary['official_final_accesses'] == 0


if __name__=='__main__':
    validate()
    print('Verified the registered multilingual training, restored checkpoint and matched results.')
