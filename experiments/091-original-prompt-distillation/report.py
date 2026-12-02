"""Recompute the fixed training counts and whole-program development and retention outcomes."""
from collections import Counter
import csv
import json
from math import isclose
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MODELS = ('base','065','088','091')


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def validate():
    design = read(ROOT/'design.json')
    assert design['parent_checkpoint']=='088-interface-demonstration-replay'
    assert design['updates']==14 and design['total_records']==56 and design['epochs']==2
    assert design['training_examples']=={'object_repairs':7,'array_retention':6,'repository_actions':14}
    assert design['development']['function_gate']=={'existing':17,'fresh':7}
    assert design['fit_groups']=={'object_repair':7,'array_retention':6,'other_object':7,'other_array':9}
    registration = ROOT/'training-registration.json'
    if registration.is_file():
        reg=read(registration)
        assert reg['registered_updates']==14 and reg['training_records']==56 and reg['tokens_by_label_mode']['edit']==14
        assert reg['optimizer_updates_at_registration']==reg['official_final_accesses']==0
    for p in ROOT.glob('results/*/training-evidence.json'):
        ev=read(p)
        samples=rows(p.parent/'records.csv')
        assert len(samples)==56 and len(ev['updates'])==14
        assert [r['label_mode'] for r in samples]==['whole','edit','retain','action']*14
        assert all(int(r['supervised_tokens'])==1 for r in samples if r['label_mode']=='edit')
        assert ev['metrics']['saved_reload_greedy_ids_equal'] and read(p.parent/'summary.json')['independent_restore']
    for p in ROOT.glob('results/*/paired-scores.csv'):
        scores=rows(p)
        pairs={(r['suite'],r['slot'],r['model']):r for r in scores}
        cases={(s,i) for s,i,m in pairs}
        assert len(cases)==48 and len(pairs)==len(scores)==192 and set(pairs)=={(s,i,m) for s,i in cases for m in MODELS}
        summary=read(p.parent/'summary.json')
        for group,n in (('existing',27),('fresh',9),('transfer',12)):
            cohort=[(s,i) for s,i in cases if (s if s in ('fresh','transfer') else 'existing')==group]
            assert len(cohort)==n
            for model in MODELS:
                passed=sum(pairs[s,i,model]['passed']==pairs[s,i,model]['native_replay_agrees']=='True' for s,i in cohort)
                assert passed==summary['passed'][group][model]
        totals=summary['passed']
        assert summary['function_gate_passed']==(totals['existing']['091']>=17 and totals['fresh']['091']>=7)
        assert summary['new_model_calls']==48 and summary['restored_control_answers']==144 and summary['official_final_accesses']==0
    for p in ROOT.glob('results/*/training-fit.csv'):
        records=rows(p)
        assert len(records)==len({r['slot'] for r in records})==29
        assert Counter(r['group'] for r in records)==design['fit_groups']
        summary=read(p.parent/'summary.json')
        for group in design['fit_groups']:
            cohort=[r for r in records if r['group']==group]
            for model in ('088','091'):
                assert sum(r['passed_'+model]=='True' for r in cohort)==summary['groups'][group][model]
        assert summary['new_model_calls']==29 and summary['new_native_replays']==58 and summary['official_final_accesses']==0
    for path in ROOT.glob('results/*/first-token-learning.csv'):
        training_dir, = [p.parent for p in ROOT.glob('results/*/training-evidence.json')]
        fit_path, = ROOT.glob('results/*/training-fit.csv')
        training = {int(r['update']):r for r in rows(training_dir/'records.csv') if r['label_mode']=='edit'}
        fitted = {r['slot']:r for r in rows(fit_path) if r['group']=='object_repair'}
        forks = rows(path)
        assert len(forks)==len(fitted)==7 and {r['slot'] for r in forks}==set(fitted)
        visits = set()
        choices = {'shared_prefix_not_reached','teacher_token','original_wrong_token','other_token_at_same_prefix'}
        for row in forks:
            assert row['whole_program_passed']==fitted[row['slot']]['passed_091'] and row['greedy_choice'] in choices
            assert int(row['first_differing_position_zero_based'])>=0
            for visit in (1,2):
                update=int(row[f'visit_{visit}_update'])
                assert update not in visits and int(training[update]['epoch'])==visit
                assert isclose(float(training[update]['loss']),float(row[f'visit_{visit}_loss']),rel_tol=1e-10)
                visits.add(update)
        assert visits==set(training)
        evidence=read(training_dir/'summary.json')
        inventory=read(path.parent/'source-inventory.json')
        assert inventory['archive_sha256']==evidence['archive_sha256']
        assert inventory['source_count']==sum(inventory['sources_by_license'].values())
        assert inventory['this_update_occurrences']==design['total_records']
        assert inventory['inherited_training_occurrences']+design['total_records']==inventory['total_training_occurrences']
        assert inventory['all_pinned_notices_match'] and inventory['recorded_pattern_scan_clear']
        assert inventory['additional_scope_or_file_notices']<inventory['notice_files_checked']
        assert inventory['official_final_accesses']==inventory['modelscope_writes']==0
    for path in ROOT.glob('results/*/paired-executions.csv'):
        records=rows(path)
        summary=read(path.parent/'summary.json')
        rules=read(ROOT/'argument-replay-design.json')
        assert len({r['slot'] for r in records})==len(records)==rules['population']
        assert Counter(r['language'] for r in records)==rules['by_language']
        assert sum(int(r['cases']) for r in records)==summary['input_cases']==rules['source_case_count']
        assert summary['native_case_executions']==rules['replays_per_arm']*len(rules['arms'])*summary['input_cases']
        for row in records:
            assert row['double_replay_agrees']==row['reference_passed']=='True'
            for arm in ('original','adapted'):
                passed=int(row[arm+'_passed_cases'])
                cases=int(row['cases'])
                assert 0<=passed<=cases and (row[arm+'_passed']=='True')==(passed==cases)
            if row['changed']=='False':
                assert row['original_passed_cases']==row['adapted_passed_cases']
        for label,taught in [('all',None),('taught','True'),('other','False')]:
            group=[r for r in records if taught is None or r['taught_in_091']==taught]
            before=[r['original_passed']=='True' for r in group]
            after=[r['adapted_passed']=='True' for r in group]
            assert summary['groups'][label]=={
                'tasks':len(group),'original':sum(before),'after_interface_edit':sum(after),
                'gains':sum(b and not a for a,b in zip(before,after)),
                'regressions':sum(a and not b for a,b in zip(before,after))}
        assert summary['new_verified_pairs']==sum(r['new_verified_pair']=='True' for r in records)
        assert summary['source_code_edits']==sum(r['changed']=='True' for r in records)
        assert 0<=summary['distinct_targets_after_prior_bank_and_development_check']<=summary['new_verified_pairs']-summary['development_overlap_exclusions']
        assert summary['model_generations']==summary['optimizer_updates']==summary['official_final_accesses']==0
        coverage = path.parent/'two-bank-inputs.csv'
        if coverage.is_file():
            members = rows(coverage)
            earlier, = (ROOT.parent/'087-call-contract-repairs').glob('results/*/outcomes.csv')
            expected = {(name,r['slot']) for name,bank in [('087',rows(earlier)),('091',records)]
                        for r in bank if r['new_verified_pair']=='True'}
            assert len(members)==len(expected) and {(m['bank'],m['slot']) for m in members}==expected
            for slot in {m['slot'] for m in members}:
                assert len({(m['family_group'],m['language']) for m in members if m['slot']==slot})==1
            prior={m['slot'] for m in members if m['bank']=='087'}
            current=[m for m in members if m['bank']=='091']
            tallies=read(path.parent/'two-bank-coverage.json')
            assert tallies['087_demonstrations']==len(prior) and tallies['091_admitted_programs']==len(current)
            assert tallies['all_distinct_inputs']==len({m['slot'] for m in members})
            assert tallies['all_distinct_families']==len({m['family_group'] for m in members})
            assert tallies['091_additional_inputs_vs_087']==len({m['slot'] for m in current}-prior)
            assert tallies['091_additional_families_vs_087']==len({m['family_group'] for m in current}-
                {m['family_group'] for m in members if m['bank']=='087'})
            assert tallies['091_inputs_outside_prior_training']==sum(m['used_in_085_088_or_091']=='False' for m in current)
            assert tallies['091_languages']==dict(Counter(m['language'] for m in current))


if __name__=='__main__':
    validate()
    print('Verified original-prompt training and available paired results.')
