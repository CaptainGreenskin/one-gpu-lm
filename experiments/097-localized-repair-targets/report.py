"""Check the source edits, changed token budget, restored checkpoint and paired measurements."""
import csv
from hashlib import sha256
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
CONTROL = HERE.parent/'095-parent-answer-retention'
MODELS = ('base','091','095','097')


def read(path):
    return json.loads(path.read_bytes())


def table(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def validate():
    rules = read(HERE/'design.json')
    control = read(CONTROL/'design.json')
    fields = ('parent_checkpoint','parent_adapter_sha256','parent_protocol_sha256','recipe','collection_roles','updates','total_records')
    assert all(rules[k]==control[k] for k in fields)
    assert rules['optimizer_updates_at_registration']==rules['official_final_accesses']==0 and not rules['weights_public']
    intervention = rules['localized_intervention']
    source = read(HERE.parents[1]/intervention['source_report'])
    assert intervention['training_tasks']==source['verified_edits']==10
    assert rules['updates']==10 and rules['total_records']==40 and intervention['identical_control_occurrences']==20
    counts=intervention['counts']
    expected={'reference_tokens':'reference_total_answer_tokens','localized_tokens':'edited_total_answer_tokens',
              'reference_interval':'reference_interval_tokens','localized_interval':'edited_interval_tokens',
              'original_cases':'original_cases','extra_cases':'additional_cases'}
    assert counts == {k:source[v] for k,v in expected.items()}
    assert rules['development']['function_gate']==control['development']['function_gate']=={'existing':17,'fresh':7}
    assert rules['development']['max_input_tokens']==8192 and rules['development']['max_output_tokens']==512
    registration=HERE/'training-registration.json'
    if registration.exists():
        prior, actual=read(CONTROL/registration.name),read(registration)
        assert actual['registered_updates']==10 and actual['training_records']==40
        labels=dict(prior['tokens_by_label_mode'],whole=counts['localized_tokens'],edit=counts['localized_interval'])
        assert labels==actual['tokens_by_label_mode'] and sum(labels.values())==actual['supervised_tokens']
        assert actual['input_tokens']==prior['input_tokens']+2*(counts['localized_tokens']-counts['reference_tokens'])
    recovery=HERE/'audit-recovery.json'
    if recovery.exists():
        decision=read(recovery)
        assert decision['original_trainer_sha256']==sha256((HERE/'train.py').read_bytes()).hexdigest()
        assert decision['retry_trainer_sha256']==sha256((HERE/'retry.py').read_bytes()).hexdigest()
        assert decision['first_completed_updates']==10 and decision['first_observed_records']==40
        assert decision['first_development_calls']==decision['first_final_accesses']==0
        assert decision['first_reported_protocol_sha256']!=decision['first_registered_protocol_sha256']==read(registration)['protocol_sha256']
    second=HERE/'retry-training-registration.json'
    if second.exists():
        before,after=read(registration),read(second)
        assert after['protocol_sha256']!=before['protocol_sha256']
        assert all(before[k]==after[k] for k in before if k!='protocol_sha256')
    for path in HERE.glob('results/*/training-evidence.json'):
        training=read(path)
        summary=read(path.parent/'summary.json')
        assert training['protocol_sha256']==read(second)['protocol_sha256']
        assert len(training['updates'])==rules['updates'] and len(training['records'])==40
        assert summary['independent_restore'] and summary['saved_reload_greedy_ids_equal'] and summary['restored_tensors']==992
        assert summary['trainable_parameters']==58363904 and not summary['official_final_accesses']
        items=table(path.parent/'records.csv')
        old_path,=CONTROL.glob('results/*/records.csv')
        for current, previous in zip(items,table(old_path),strict=True):
            assert current['record']==previous['record'] and current['label_mode']==previous['label_mode']
            if current['label_mode'] in ('retain','action'):
                assert current['tokens']==previous['tokens'] and current['supervised_tokens']==previous['supervised_tokens']
        attestation=path.parent/'audit-replay.json'
        if attestation.exists():
            audit=read(attestation)
            first,repeat=read(registration),read(second)
            assert audit['first_reported_protocol_sha256']==decision['first_reported_protocol_sha256']
            assert audit['first_registered_protocol_sha256']==first['protocol_sha256']
            assert audit['retry_reported_protocol_sha256']==training['protocol_sha256']==repeat['protocol_sha256']
            assert audit['optimizer_inputs_sha256']==first['ids_sha256']==repeat['ids_sha256']
            assert audit['optimizer_labels_sha256']==first['labels_sha256']==repeat['labels_sha256']
            assert audit['same_weight_bytes']==(audit['first_weights_sha256']==audit['restored_retry_weights_sha256'])
            assert audit['total_optimizer_updates_executed']==20 and audit['accepted_candidate_updates']==10
            assert audit['retry_archive_sha256']==summary['archive_sha256'] and audit['restored_tensors']==summary['restored_tensors']
            values=audit['tensor_comparison']
            assert audit['comparison_worker_sha256']==sha256((HERE/'compare_tensors.py').read_bytes()).hexdigest()
            assert values['tensors']==summary['restored_tensors'] and values['elements']==summary['trainable_parameters']
            assert 0<=values['numerically_unequal_parameters']<=values['elements'] and 0<=values['numerically_unequal_tensors']<=values['tensors']
            assert (values['numerically_unequal_parameters']==0)==(values['max_absolute_difference']==values['rms_difference']==0)
            assert audit['training_record_count']==40 and audit['optimization_seconds'][1]==summary['training_seconds']
    for path in HERE.glob('results/*/paired-scores.csv'):
        scores=table(path)
        by={(r['suite'],r['slot'],r['model']):r for r in scores}
        summary=read(path.parent/'summary.json')
        assert len(by)==len(scores)==192
        for group,size in [('existing',27),('fresh',9),('transfer',12)]:
            questions={(s,i) for s,i,_ in by if (s if s in ('fresh','transfer') else 'existing')==group}
            assert len(questions)==size
            for k in questions:
                assert len({tuple(by[(*k,m)][n] for n in ('input_tokens','condition','cases','language')) for m in MODELS})==1
            won={m:{k for k in questions if by[(*k,m)]['passed']=='True' and by[(*k,m)]['native_replay_agrees']=='True'} for m in MODELS}
            assert summary['passed'][group]=={m:len(tasks) for m,tasks in won.items()}
            assert summary['candidate_vs'][group]=={m:{'gains':len(won['097']-won[m]),'regressions':len(won[m]-won['097'])} for m in MODELS[:-1]}
        assert summary['function_gate_passed']==all(summary['passed'][g]['097']>=v for g,v in rules['development']['function_gate'].items())
        assert summary['new_model_calls']==48 and summary['new_native_replays']==96 and summary['official_final_accesses']==0
        gap=path.parent/'fresh-gap.json'
        if gap.exists():
            audit=read(gap)
            records=table(path.parent/'fresh-gap.csv')
            assert len(records)==audit['tasks']==9 and len({r['slot'] for r in records})==9
            for row in records:
                for model in ('095','097'):
                    source=by['fresh',row['slot'],model]
                    assert source['language']==row['language'] and source['passed']==row[model+'_passed']
                    assert source['output_tokens']==row[model+'_output_tokens']
                    if row[model+'_capped']=='True':
                        assert int(source['output_tokens'])==rules['development']['max_output_tokens']
                assert row['097_native_reason']==by['fresh',row['slot'],'097']['reason']
                assert row['097_passed_cases']==by['fresh',row['slot'],'097']['passed_cases']
            misses=[r for r in records if r['097_passed']=='False']
            assert audit['candidate_passed']==9-len(misses)==summary['passed']['fresh']['097']
            assert audit['capped_python_failures_with_parse_errors']==sum(r['097_capped']=='True' and r['language']=='python'
                       and r['097_python_parse'] not in ('parsed','not_python') for r in misses)
            assert audit['uncapped_failures']==sum(r['097_capped']=='False' for r in misses)
            assert audit['gains_vs_095']==summary['candidate_vs']['fresh']['095']['gains']
            assert audit['regressions_vs_095']==summary['candidate_vs']['fresh']['095']['regressions']
            assert audit['new_model_calls']==audit['official_final_accesses']==0
    for path in HERE.glob('results/*/paired-retention.csv'):
        records=table(path)
        actual=read(path.parent/'summary.json')
        assert [(int(r['slot']),r['role']) for r in records]==[(r['slot'],r['role']) for r in rules['collection_roles']]
        for role,n in [('repair',10),('retention',7),('reserved',3)]:
            subset=[r for r in records if r['role']==role]
            assert len(subset)==n
            for model in ('091','095','097'):
                count=0
                for r in subset:
                    passed=int(r[model+'_passing_cases'])==int(r['cases']) and r[model+'_replay_agrees']=='True'
                    assert passed==(r[model+'_passed']=='True')
                    count+=passed
                assert actual['passed'][role][model]==count
        assert actual['new_model_calls']==20 and actual['new_native_replays']==40 and actual['official_final_accesses']==0


if __name__=='__main__':
    validate()
    print('Verified the matched localized-target intervention and any physically measured results.')
