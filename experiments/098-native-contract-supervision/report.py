"""Recalculate the contract decisions, optimizer accounting and matched evaluation outcomes."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import runpy

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
MODELS=('base','091','097','098')


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def verify():
    design=read(HERE/'design.json')
    evidence=read(HERE/'contract-evidence.json')
    source=read(ROOT/design['encoded_source_report'])
    earlier=read(HERE.parent/'097-localized-repair-targets/design.json')
    assert all(design[k]==earlier[k] for k in ('parent_checkpoint','parent_protocol_sha256','parent_adapter_sha256','recipe','updates','total_records'))
    assert all(design['development'][k]==earlier['development'][k] for k in ('function_gate','repository_gate','calls_per_function','max_input_tokens','max_output_tokens','decode'))
    assert not design['weights_public'] and design['optimizer_updates_at_registration']==design['official_final_accesses']==0
    assert sha256((HERE/'contract-evidence.json').read_bytes()).hexdigest()==design['witness_evidence_sha256']
    assert sha256((HERE/'witness.py').read_bytes()).hexdigest()==evidence['worker_sha256']
    candidates={r['module']:r for r in evidence['dispositions']}
    assert len(candidates)==len(evidence['dispositions'])==19 and candidates.keys()=={r['module'] for r in source['rows']}
    assert source['reserved_in_export']==0 and evidence['two_096_reserved_excluded'] and evidence['checks_selected_after_096']
    assert evidence['model_calls']==evidence['official_final_accesses']==0 and evidence['native_program_executions']==28
    confirmed=set()
    for r in evidence['checks']:
        n=r['semantic_cases']
        for role in ('original','target'):
            assert r[role]['first']==r[role]['again'] and all(type(b) is bool for b in r[role]['first'])
        if all(r['target']['first'][:n]) and not all(r['original']['first'][:n]):
            confirmed.add(r['module'])
        else:
            assert r['module']=='m17' and n==3
            assert r['original']['first']==[True,True,True,True,False] and r['target']['first']==[True,True,True,False,True]
    selected=[r for r in candidates.values() if r['disposition']=='used']
    repairs={r['module'] for r in selected if r['role']=='repair'}
    assert repairs==confirmed and len(repairs)==evidence['observed_semantic_repairs']==6
    assert len(selected)==evidence['selected_function_sources']==16 and Counter(r['role'] for r in selected)=={'repair':6,'retention':10}
    assert Counter(r['target_source'] for r in selected)=={'tested_source_reference':5,'verified_student_repair':1,'original_passing_student':10}
    assert set(r['module'] for r in candidates.values() if r['disposition']=='unscheduled_retention_external_reference')=={'m18','m22'}
    assert design['held_source_probe']['tasks']==21 and design['held_source_probe']['changes_release_threshold'] is False
    sibling_scores=HERE/'sibling-comparison.json'
    if sibling_scores.exists():
        assert read(sibling_scores)==runpy.run_path(str(HERE/'compare_siblings.py'))['compare']()
    for key,h in design['reused_code_sha256'].items():
        assert sha256((ROOT/key).read_bytes()).hexdigest()==h
    registration=HERE/'training-registration.json'
    if registration.exists():
        frozen=read(registration)
        assert frozen['registered_updates']==10 and frozen['training_records']==40 and frozen['optimizer_updates_at_registration']==0
        assert frozen['design_sha256']==sha256((HERE/'design.json').read_bytes()).hexdigest()
        assert set(frozen['tokens_by_label_mode'])=={'whole','edit','retain','action'} and sum(frozen['tokens_by_label_mode'].values())==frozen['supervised_tokens']
        assert frozen['tokens_by_label_mode']['action']==read(HERE.parent/'097-localized-repair-targets/retry-training-registration.json')['tokens_by_label_mode']['action']
    for p in HERE.glob('results/*/training-evidence.json'):
        measured=read(p)
        frozen=read(registration)
        summary=read(p.parent/'summary.json')
        rec=rows(p.parent/'records.csv')
        assert len(rec)==40 and [r['label_mode'] for r in rec]==['whole','edit','retain','action']*10
        assert measured['protocol_sha256']==frozen['protocol_sha256'] and not measured['final_test_opened']
        assert sum(int(r['tokens']) for r in rec)==summary['input_tokens']==frozen['input_tokens']
        assert all(sum(int(r['supervised_tokens']) for r in rec if r['label_mode']==m)==v for m,v in frozen['tokens_by_label_mode'].items())
        assert summary['independent_restore'] and summary['saved_reload_greedy_ids_equal'] and summary['restored_tensors']==992
    for p in HERE.glob('results/*/paired-scores.csv'):
        score=rows(p)
        summary=read(p.parent/'summary.json')
        keyed={(r['suite'],r['slot'],r['model']):r for r in score}
        assert len(keyed)==len(score)==192
        for group,size in (('existing',27),('fresh',9),('transfer',12)):
            tasks={(s,i) for s,i,_ in keyed if (s if s in ('fresh','transfer') else 'existing')==group}
            assert len(tasks)==size and all(len({tuple(keyed[s,i,m][k] for k in ('language','condition','input_tokens','cases')) for m in MODELS})==1 for s,i in tasks)
            solved={m:{(s,i) for s,i in tasks if keyed[s,i,m]['passed']=='True' and keyed[s,i,m]['native_replay_agrees']=='True'} for m in MODELS}
            assert summary['passed'][group]=={m:len(v) for m,v in solved.items()}
            assert summary['candidate_vs'][group]=={m:{'gains':len(solved['098']-solved[m]),'regressions':len(solved[m]-solved['098'])} for m in MODELS[:-1]}
        assert summary['function_gate_passed']==all(summary['passed'][k]['098']>=v for k,v in design['development']['function_gate'].items())
        assert summary['new_model_calls']==48 and summary['new_native_replays']==96 and summary['official_final_accesses']==0
    for p in HERE.glob('results/*/source-fit.csv'):
        records=rows(p)
        summary=read(p.parent/'summary.json')
        assert len(records)==len({r['module'] for r in records})==21 and summary['new_calls']==21 and summary['native_repeats']==42
        for group,n in (('repair',6),('retention',10),('unscheduled_success',2),('punctuation_conflict',1),('reserved',2)):
            subset=[r for r in records if r['group']==group]
            assert len(subset)==n and summary['passed'][group]=={m:sum(r[m+'_passed']=='True' for r in subset) for m in ('091','098')}
        assert summary['official_final_accesses']==0 and not summary['weights_public']


if __name__=='__main__':
    verify()
    print('Verified native behavioral evidence, training budget and all published physical results.')
