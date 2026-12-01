"""Check the 069 data and evaluation registration without a GPU."""

import json
import csv
import math
from collections import Counter
from hashlib import sha256
from pathlib import Path

from prompts import grounded_prompt


ROOT=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def registration():
    d=read(ROOT/'collection-design.json')
    assert d['distinct_contracts']==d['training_functions']==sum(d['languages'].values())
    assert sum(d['original_failure_types'].values())==d['distinct_contracts']
    assert d['native_assertions']==d['original_cases']+d['hidden_additional_training_probes']
    assert d['optimizer_updates']==d['final_test_accesses']==0 and not d['weights_public']
    assert sha256((ROOT/'prompts.py').read_bytes()).hexdigest()==d['prompt_builder_sha256']
    prompt=grounded_prompt('Native interface',{'input':[1],'expected':9},{'returned':2})
    assert 'Native interface' in prompt and '"expected":9' in prompt and '"returned":2' in prompt
    if (ROOT/'training-reference-audit.json').is_file():
        edge=read(ROOT/'training-reference-audit.json')
        assert edge['post_registration'] and edge['registered_target_sha256']!=edge['corrected_target_sha256']
        assert edge['registered_original_cases_passed']==edge['original_cases']
        assert 0<edge['registered_supplemental_signed_overflows']<=edge['supplemental_cases']
        assert edge['widened_reference_cases_passed']==edge['original_cases']+edge['supplemental_cases']
        assert edge['optimizer_updates']==edge['final_test_accesses']==0
    if (ROOT/'supplemental-cpp-audit.json').exists():
        extra=read(ROOT/'supplemental-cpp-audit.json')
        rows,totals=extra['training_references'],extra['totals']
        assert [r['slot'] for r in rows]==list(range(1,totals['checked_tasks']+1))
        for field in ('original_cases','supplemental_cases','registered_original_pass','registered_supplemental_pass',
                      'registered_supplemental_signed_overflows','future_reference_pass'):
            assert sum(r[field] for r in rows)==totals[field]
        assert totals['original_cases']==totals['registered_original_pass']
        assert totals['supplemental_cases']==totals['registered_supplemental_pass']+totals['registered_supplemental_signed_overflows']
        assert totals['future_reference_pass']==totals['original_cases']+totals['supplemental_cases']
        assert sum(r['registered_target_sha256']!=r['future_reference_sha256'] for r in rows)==totals['affected_tasks']
        assert extra['trained_on_registered_versions'] and extra['post_registration']
        assert extra['new_model_calls']==extra['optimizer_updates']==extra['final_test_accesses']==0
    return d


def csv_rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def teacher(folder,design):
    rows=csv_rows(folder/'teacher.csv')
    assert [int(r['slot']) for r in rows]==list(range(1,design['training_functions']+1))
    assert dict(Counter(r['language'] for r in rows))==design['languages']
    assert dict(Counter(r['failure_type'] for r in rows))==design['original_failure_types']
    accepted=0
    by_type=Counter()
    for r in rows:
        n,probes,total,extra=map(int,(r['original_n'],r['probes_n'],r['original_pass'],r['probes_pass']))
        assert 0<=total<=n and 0<=extra<=probes and 0<int(r['input_tokens'])<=design['max_input_tokens']
        assert 0<int(r['output_tokens'])<=design['max_generated_tokens']
        complete=total==n and extra==probes and not int(r['hit_limit'])
        assert bool(int(r['admitted']))==complete
        if complete:
            accepted+=1; by_type[r['failure_type']]+=1
    return {'tasks':len(rows),'teacher_targets':accepted,'fallback_targets':len(rows)-accepted,
            'teacher_targets_by_prior_failure':dict(sorted(by_type.items())),
            'copied_prior_draft':sum(int(r['copied_draft']) for r in rows),
            'hit_output_cap':sum(int(r['hit_limit']) for r in rows),
            'original_cases_passed':sum(int(r['original_pass']) for r in rows),
            'original_cases':sum(int(r['original_n']) for r in rows),
            'additional_probes_passed':sum(int(r['probes_pass']) for r in rows),
            'additional_probes':sum(int(r['probes_n']) for r in rows)}


def training(folder,design):
    spec,registration=read(ROOT/'training-design.json'),read(ROOT/'training-registration.json')
    metrics=read(folder/'measurements.json')
    curve,updates=csv_rows(folder/'records.csv'),csv_rows(folder/'updates.csv')
    assert spec['reference_trainer_sha256']==sha256((ROOT.parent/'066-multilingual-function-practice'/'train.py').read_bytes()).hexdigest()
    assert registration['design_sha256']==sha256((ROOT/'training-design.json').read_bytes()).hexdigest()
    for p,digest in registration['source_sha256'].items():
        assert sha256((ROOT.parent.parent/p).read_bytes()).hexdigest()==digest
    assert len(curve)==spec['total_records']==registration['training_records']==metrics['action_records_consumed']
    assert len(updates)==spec['optimizer_updates']==registration['registered_updates']==metrics['optimizer_steps']
    assert metrics['saved_reload_greedy_ids_equal'] and metrics['frozen_files_unchanged'] and metrics['restored_off_workstation']
    assert metrics['input_tokens']==sum(int(r['tokens']) for r in curve)==registration['input_tokens']
    assert metrics['supervised_tokens']==sum(int(r['supervised_tokens']) for r in curve)==registration['supervised_tokens']
    assert [int(r['record']) for r in curve]==list(range(1,len(curve)+1))
    assert [int(r['step']) for r in updates]==list(range(1,len(updates)+1))
    assert all(math.isfinite(float(r['loss'])) and int(r['update'])==1+i//4 for i,r in enumerate(curve))
    assert all(int(r['records'])==4 and math.isfinite(float(r['grad_norm'])) for r in updates)
    assert metrics['notice_inventory_verified'] and metrics['final_test_accesses']==0 and not metrics['weights_published']
    evidence=teacher(folder,design)
    assert spec['target_kinds'].get('069_teacher',0)==evidence['teacher_targets']
    assert spec['target_kinds'].get('verified_fallback',0)==evidence['fallback_targets']
    assert sum(spec['target_kinds'].values())==spec['function_count']==48
    overlap=read(folder/'curriculum-overlap.json')
    assert (overlap['new_project_authored_contracts']+overlap['old_tasks_with_explicit_training_contract_clarification']
            +overlap['previous_training_prompts_reused_verbatim'])==overlap['current_contracts']==spec['function_count']
    assert overlap['teacher_targets_from_069']==evidence['teacher_targets']
    return {'functions':spec['function_count'],'repository_actions':spec['repository_replay_records'],
            'updates':len(updates),'trainable_parameters':metrics['trainable_parameters'],'teacher':evidence}


def development(folder):
    rows=csv_rows(folder/'matched-functions.csv')
    sizes={'initial':6,'composed':12,'independent':9,'fresh':9}
    answers={(r['suite'],int(r['slot']),r['model']):int(r['passed']) for r in rows}
    arms=('base','065','069')
    expected={(s,i,m) for s,n in sizes.items() for i in range(1,n+1) for m in arms}
    assert set(answers)==expected and len(rows)==len(expected) and all(v in (0,1) for v in answers.values())
    assert all(0<int(r['output_tokens'])<=512 for r in rows)
    reasons={'ok','wrong_answer','compile_error','runtime_error','timeout','output_limit','invalid_output'}
    assert all(r['reason'] in reasons and (r['reason']=='ok')==bool(int(r['passed'])) and int(r['passed_cases'])>=0
               for r in rows)
    diagnostics={}
    for arm in arms:
        samples=[r for r in rows if r['model']==arm]
        diagnostics[arm]={'first_failing_reason':dict(sorted(Counter(r['reason'] for r in samples if r['reason']!='ok').items())),
                          'outputs_at_512_tokens':sum(int(r['output_tokens'])==512 for r in samples)}
    panels={}
    for label,suites in [*[(s,[s]) for s in sizes],('existing',['initial','composed','independent']),('all',list(sizes))]:
        keys=[(s,i) for s in suites for i in range(1,sizes[s]+1)]
        passed={m:sum(answers[s,i,m] for s,i in keys) for m in arms}
        gains=sum(answers[s,i,'069'] and not answers[s,i,'065'] for s,i in keys)
        losses=sum(answers[s,i,'065'] and not answers[s,i,'069'] for s,i in keys)
        panels[label]={'tasks':len(keys),'passed':passed,'gains_vs_065':gains,'regressions_vs_065':losses}
    existing,fresh=panels['existing']['passed'],panels['fresh']['passed']
    return {'panels':panels,'diagnostics':diagnostics,
            'function_gate_passed':existing['069']>existing['065'] and fresh['069']>=max(fresh['base'],fresh['065']),
            'final_test_accesses':0,'weights_published':False}


def training_fit(folder,design):
    rows=csv_rows(folder/'matched-training.csv')
    assert [int(r['slot']) for r in rows]==list(range(1,design['training_functions']+1))
    assert dict(Counter(r['kind'] for r in rows))==design['target_kinds']
    assert dict(Counter(r['language'] for r in rows))==design['languages']
    assert sum(int(r['cases']) for r in rows)==design['native_assertions']
    def summary(group):
        result={'functions':len(group),'native_assertions':sum(int(r['cases']) for r in group)}
        for arm in ('parent','candidate'):
            total=0; solved=0
            for r in group:
                passed=int(r[arm+'_passed']); n=int(r['cases'])
                assert 0<=passed<=n and (passed==n)==(r[arm+'_reason']=='ok')
                assert 0<int(r[arm+'_tokens'])<=design['max_generated_tokens']
                total+=passed;solved+=passed==n
            result[arm]={'functions_solved':solved,'passing_assertions':total,
                         'at_output_cap':sum(int(r[arm+'_hit_cap']) for r in group)}
        result['unchanged_programs']=sum(int(r['same_program']) for r in group)
        result['exact_training_targets']=sum(int(r['matches_training_target']) for r in group)
        return result
    return {'all':summary(rows),'by_training_target':{k:summary([r for r in rows if r['kind']==k])
            for k in sorted(design['target_kinds'])},'selection':'Previously failed, byte-identical training prompts',
            'final_test_accesses':0,'weights_public':False}


def replay_training_contracts(folder):
    evidence = read(folder/'contract-replays.json')
    original = ROOT/'results'/evidence['original_results_directory']/'matched-training.csv'
    assert sha256(original.read_bytes()).hexdigest() == evidence['original_score_csv_sha256']
    expected = {int(row['slot']): row for row in csv_rows(original) if row['candidate_reason'] == 'ok'}
    tasks = evidence['tasks']
    assert len(tasks) == len(expected) and {t['slot'] for t in tasks} == set(expected)
    assert evidence['new_model_calls'] == evidence['final_test_accesses'] == 0
    assert not evidence['used_for_checkpoint_selection']
    totals = {split: {arm: Counter() for arm in ('065','069','reference')}
              for split in ('original','supplemental')}
    receipts = set()
    for task in tasks:
        prior = expected[task['slot']]
        assert task['language'] == prior['language'] and task['original_cases'] == int(prior['cases'])
        receipts.update((task['parent_receipt'],task['child_receipt']))
        js = task['language'] == 'javascript'
        modes = ('value_and_input',) if js else ('native','ubsan')
        control = 'mutation_control' if js else 'constant_control'
        runs = {(row['arm'],row['mode']): row for row in task['records']}
        assert len(runs) == len(task['records'])
        assert set(runs) == {(arm,mode) for arm in ('065','069','reference',control) for mode in modes}
        for arm in ('065','069','reference',control):
            assert len({runs[arm,mode]['program_sha256'] for mode in modes}) == 1
            for split in totals:
                n = task[split+'_cases']
                assert n > 0
                for mode in modes:
                    measured = runs[arm,mode]['groups'][split]
                    assert 0 <= measured['all_contracts'] <= measured['correct_returns'] <= measured['valid_returns'] <= n
                    assert measured['cases'] == sum(measured['outcomes'].values()) == n
                    assert measured['all_contracts'] == measured['outcomes'].get('ok',0)
                native = runs[arm,modes[0]]['groups'][split]
                checked = runs[arm,modes[-1]]['groups'][split]
                if arm == control:
                    if js:
                        reference = runs['reference',modes[0]]['groups'][split]
                        assert native['correct_returns'] == reference['correct_returns']
                        assert native['unchanged_inputs'] == native['all_contracts'] == 0
                    continue
                if split == 'original' and arm in ('065','069'):
                    assert native['correct_returns'] == int(prior['parent_passed' if arm == '065' else 'candidate_passed'])
                totals[split][arm].update(cases=n, correct_returns=native['correct_returns'],
                                          additional_check_passes=checked['all_contracts'],
                                          functions=int(native['correct_returns'] == checked['all_contracts'] == n))
    assert len(receipts) == 2*len(tasks) and all(len(receipt)==64 for receipt in receipts)
    diagnosis = read(folder/'javascript-output-length.json')
    js_task, = (t for t in tasks if t['slot'] == diagnosis['slot'] and t['language'] == 'javascript')
    student, = (r for r in js_task['records'] if r['arm'] == '069')
    assert diagnosis['archived_request'] == js_task['child_receipt']
    assert diagnosis['supplemental_probes_sha256'] == js_task['probes_sha256']
    assert student['program_sha256'] == diagnosis['recorded_program_sha256'] != diagnosis['single_edit_sha256']
    assert diagnosis['new_model_calls'] == diagnosis['optimizer_updates'] == diagnosis['final_test_accesses'] == 0
    assert not diagnosis['used_for_070_selection']
    for split, values in diagnosis['groups'].items():
        assert values['old_correct'] + values['mismatches'] == values['cases']
        assert values['shorter_expected'] == values['trailing_null_only'] == values['mismatches']
        assert values['unchanged_inputs_both'] == values['new_correct'] == values['cases']
        if split in student['groups']:
            assert student['groups'][split]['correct_returns'] == values['old_correct']
            assert student['groups'][split]['cases'] == values['cases']
    return {'tasks':len(tasks),'distinct_archived_generations':len(receipts),
            'splits':{s:{a:dict(counts) for a,counts in arms.items()} for s,arms in totals.items()},
            'new_model_calls':0,'final_test_accesses':0,'used_for_checkpoint_selection':False}


def repair_pair_counts(folder):
    raw = read(folder/'verified-pairs.json')
    original = ROOT/'results'/raw['original_results_directory']/'matched-training.csv'
    assert sha256(original.read_bytes()).hexdigest() == raw['original_score_csv_sha256']
    partial = {int(r['slot']):r for r in csv_rows(original)
               if int(r['cases']) > int(r['candidate_passed']) > 0 and 2*int(r['candidate_passed']) >= int(r['cases'])}
    rows = {row['slot']:row for row in raw['partial_tasks']}
    assert set(rows) == set(partial) and len(raw['partial_tasks']) == len(rows)
    totals = {split:Counter() for split in ('original','supplemental')}
    admitted = set()
    for slot,row in rows.items():
        assert row['language'] == partial[slot]['language']
        candidates = row['arms']
        assert set(candidates) == {'069','training_reference','repair'}
        assert candidates['069']['original']['passed_cases'] == int(partial[slot]['candidate_passed'])
        assert candidates['069']['program_sha256'] != candidates['repair']['program_sha256']
        for split,total in totals.items():
            n = row[split+'_cases']
            assert n > 0
            total['cases'] += n
            for arm,program in candidates.items():
                values = program[split]
                assert values['cases'] == n and 0 <= values['passed_cases'] <= n
                assert values['passed'] == (values['passed_cases']==n)
                total[arm] += values['passed_cases']
        eligible = (all(candidates['repair'][s]['passed'] for s in totals)
                    and all(0 < candidates[a]['target_tokens_with_eos'] <= 512 for a in ('069','repair'))
                    and all(row['prefix_tokens'] + candidates[a]['target_tokens_with_eos'] <= 8192 for a in ('069','repair')))
        assert row['admitted'] == eligible
        if eligible:
            admitted.add(slot)
    supplement = ROOT/'results'/raw['earlier_contract_directory']/'javascript-output-length.json'
    assert sha256(supplement.read_bytes()).hexdigest() == raw['earlier_contract_sha256']
    extra = read(supplement)
    assert extra['slot'] not in partial and extra['groups']['supplemental']['mismatches'] > 0
    bank = raw['encoded_bank']
    assert {r['slot'] for r in bank} == admitted | {extra['slot']}
    assert len({r['source_receipt'] for r in bank}) == len(bank) == len(admitted)+1
    for r in bank:
        assert 0 < r['prefix_tokens'] <= 8192 and r['native_assertions'] >= r['negative_failed_assertions'] > 0
        for side in ('chosen','rejected'):
            assert 0 < r[side+'_tokens'] <= 512 and r[side+'_tokens']+r['prefix_tokens'] <= 8192
            assert r[side+'_tokens'] == r['common_assistant_prefix']+r['common_assistant_suffix']+r['changed_'+side+'_span']
        assert r['chosen_sha256'] != r['rejected_sha256']
    source = read(folder/'transpose-source-audit.json')
    row = rows[source['slot']]
    assert row['arms']['training_reference']['program_sha256'] == source['registered_program_sha256']
    assert row['arms']['repair']['program_sha256'] == source['future_program_sha256']
    assert source['corrected_after_training'] and {k:v['exposures'] for k,v in source['actual_training'].items()} == {'069':1,'070e1':1,'070e2':2,'070e4':4}
    for s,g in source['groups'].items():
        assert g['registered_passes'] == row['arms']['training_reference'][s]['passed_cases']
        assert g['corrected_passes'] == row[s+'_cases'] == g['registered_passes']+sum(g['error_input_classes'].values())
    assert raw['new_model_calls'] == raw['optimizer_updates'] == raw['final_test_accesses'] == 0
    assert not raw['weights_public'] and not raw['used_for_070_selection']
    return {'partial_tasks':len(rows),'admitted_partial_pairs':len(admitted),'additional_verified_pair':extra['slot'],
            'bank_pairs':len(bank),'languages':dict(sorted(Counter(r['language'] for r in bank).items())),
            'splits':{s:dict(t) for s,t in totals.items()},'verified_training_case_executions_per_bank_arm':sum(r['native_assertions'] for r in bank),
            'new_model_calls':0,'optimizer_updates':0,'final_test_accesses':0}


if __name__=='__main__':
    spec=registration()
    for path in sorted(ROOT.glob('results/*/records.csv')):
        assert training(path.parent,spec)==read(path.with_name('summary.json'))
        assert path.with_name('training.png').is_file()
    for path in sorted(ROOT.glob('results/*/matched-functions.csv')):
        assert development(path.parent)==read(path.with_name('summary.json'))
        assert path.with_name('matched-functions.png').is_file()
    if (ROOT/'training-fit-design.json').exists():
        fit=read(ROOT/'training-fit-design.json')
        assert fit['new_candidate_calls']==fit['training_functions']==sum(fit['target_kinds'].values())
        assert fit['new_control_calls']==fit['optimizer_updates']==fit['final_test_accesses']==0
        assert fit['sample_calls_per_task']==1 and not fit['weights_public']
        for path in sorted(ROOT.glob('results/*/matched-training.csv')):
            assert training_fit(path.parent,fit)==read(path.with_name('summary.json'))
            assert path.with_name('matched-training.png').is_file()
    for path in sorted(ROOT.glob('results/*/contract-replays.json')):
        assert replay_training_contracts(path.parent) == read(path.with_name('summary.json'))
        assert path.with_name('contract-checks.png').is_file()
    for path in sorted(ROOT.glob('results/*/verified-pairs.json')):
        assert repair_pair_counts(path.parent) == read(path.with_name('summary.json'))
        assert path.with_name('program-checks.png').is_file()
    print('Verified the grounded distillation registration and available results.')
