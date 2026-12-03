"""Verify reference admissions, matched generation budgets and the published calibration readout."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
MODELS=('base','098')


def read(path):
    return json.loads(path.read_bytes())


def results(rows):
    encoded={m:{r['slot']:r for r in rows if r['model']==m} for m in MODELS}
    slots=set(range(1,9))
    assert all(set(v)==slots for v in encoded.values()) and len(rows)==16
    for slot in slots:
        a,b=(encoded[m][slot] for m in MODELS)
        assert all(a[k]==b[k] for k in ('source','input_tokens','prefix_sha256','payload_sha256'))
    scores={}
    for m,arm in encoded.items():
        scores[m]={}
        for source in ('pipe','sorted','all'):
            subset=[v for v in arm.values() if source=='all' or v['source']==source]
            scores[m][source]={
                'tasks':len(subset),'all_passed':sum(v['all_passed'] for v in subset),'capped':sum(v['capped'] for v in subset),
                'capped_incomplete':sum(v['capped'] and not v['all_passed'] for v in subset),
                'syntax_errors':sum(v['state']=='syntax_error' for v in subset),
                'natural_end':sum(v['ended'] for v in subset),'repeat_agreement':sum(v['stable'] for v in subset),
                'discovery_passed':sum(v['discovery_passed'] for v in subset),'separate_seed_passed':sum(v['separate_seed_passed'] for v in subset),
                'output_tokens':sum(v['output_tokens'] for v in subset)}
    paired=Counter()
    for slot in slots:
        a,b=(encoded[m][slot]['all_passed'] for m in MODELS)
        key='both' if a and b else 'base_only' if a else 'candidate_only' if b else 'neither'
        paired[key]+=1
    return scores,{key:paired[key] for key in ('both','base_only','candidate_only','neither')}


def verify():
    spec=read(HERE/'design.json')
    cpu=read(HERE/'source-controls.json')
    hist=read(HERE/'historical-output-coverage.json')
    arm=spec['cohorts']['sequence']
    prior=read(HERE.parent/'098-native-contract-supervision/function-development.json')
    assert all(arm[k]==prior[k] for k in ('model_id','revision','evaluation_profile_sha256','comparison_protocol_sha256','adapter_files_sha256'))
    assert arm['requests']=={m:8 for m in MODELS} and spec['max_input_tokens']==8192 and spec['max_output_tokens']==512
    assert spec['calls_per_arm_per_prompt']==1 and spec['optimizer_updates']==spec['official_final_accesses']==0 and not spec['release_gate']
    assert spec['cpu_receipt_sha256']==cpu['cpu_receipt_sha256'] and cpu['program_executions']==48
    assert Counter(r['source'] for r in cpu['rows'])=={'pipe':4,'sorted':4} and [r['slot'] for r in cpu['rows']]==list(range(1,9))
    for r in cpu['rows']:
        assert r['admitted'] and r['replays_agree'] and r['budgeted'] and 0<r['target_tokens']<=512
        for group,n in (('discovery',32),('separate_seed',16)):
            assert r[group+'_cases']==r[group+'_target_passes']==n and 0<r[group+'_mutant_failures']<=n
    for identifier,record in cpu['sources'].items():
        assert len(record['revision'])==len(record['tree'])==40 and len(record['license_sha256'])==64
        assert record['license'] in ('MIT','Apache-2.0')
    assert sum(r['calls'] for r in hist['arms'])==hist['eligible_generated_responses']==87 and hist['distinct_original_prompts']==36
    assert sum(r['capped'] for r in hist['arms'])==hist['capped_responses']==0 and hist['new_final_accesses']==0
    assert arm['worker_sha256']=={name:sha256((ROOT/path).read_bytes()).hexdigest() for name,path in spec['worker_paths'].items()}
    for table in HERE.glob('results/*/paired.csv'):
        with table.open(newline='') as f:
            rows=list(csv.DictReader(f))
        for row in rows:
            for key in ('slot','input_tokens','output_tokens','discovery_passed','separate_seed_passed'):
                row[key]=int(row[key])
            for key in ('capped','ended','stable','all_passed'):
                assert row[key] in ('True','False')
                row[key]=row[key]=='True'
            assert 0<row['input_tokens']<=8192 and 0<=row['output_tokens']<=512
            assert 0<=row['discovery_passed']<=32 and 0<=row['separate_seed_passed']<=16
            assert row['all_passed']==(row['stable'] and row['discovery_passed']==32 and row['separate_seed_passed']==16)
            assert not (row['ended'] and row['capped'])
            assert row['prefix_sha256']==cpu['rows'][row['slot']-1]['prefix_sha256']
        scores,paired=results(rows)
        summary=read(table.parent/'summary.json')
        assert summary['scores']==scores and summary['paired']==paired and summary['physical_generations']==16
        assert summary['native_program_executions']==32 and summary['model_answer_budget']==512
        assert summary['official_final_accesses']==summary['optimizer_updates']==0 and not summary['weights_public']


if __name__=='__main__':
    verify()
    print('Checked source controls, budgets and published paired calibration results.')
