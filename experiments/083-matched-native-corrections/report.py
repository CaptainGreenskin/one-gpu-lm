"""Validate matched optimizer inputs and recompute paired development scores from public CSVs."""
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent
ARMS=('local','reference')
MODELS=('base','065','083ref','083')


def read(path):
    return json.loads(path.read_bytes())


def frozen_paired():
    path=ROOT.parent/'080-native-preference-retention'/'paired.py'
    spec=importlib.util.spec_from_file_location('paired_score_080',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.paired


def development(rows, thresholds):
    panels=frozen_paired()(rows,MODELS)
    scores={model:all(panels[group]['models'][model]['passed']>=minimum for group,minimum in thresholds.items())
            for model in ('083ref','083')}
    return panels,scores


def validate():
    design=read(ROOT/'design.json')
    assert design['primary']=='local' and design['arms']==list(ARMS)
    assert design['counts']=={'correction':8,'program':57,'repository':22}
    assert design['development']['function_gate']=={'existing':17,'fresh':7}
    assert design['development']['max_input_tokens']==8192 and design['development']['max_output_tokens']==512
    assert design['development']['calls_per_function']==1 and design['official_final_accesses']==0
    assert design['split_overlap']['normalized_prompt_matches']==design['split_overlap']['same_language_reference_matches']==0
    for name,checksum in design['optimizer_source_sha256'].items():
        assert hashlib.sha256((ROOT.parents[1]/name).read_bytes()).hexdigest()==checksum
    registration=ROOT/'training-registration.json'
    if registration.is_file():
        fixed=read(registration)['arms']
        a,b=[fixed[k] for k in ARMS]
        for key in ('orders_sha256','paired_negative_sequences_sha256','encoded_anchors_sha256','registered_updates','training_records'):
            assert a[key]==b[key]
        assert a['registered_updates']==4 and a['training_records']==87 and a['ids_sha256']!=b['ids_sha256']
        assert len(a['pair_lengths'])==len(b['pair_lengths'])==8
        for x,y in zip(a['pair_lengths'],b['pair_lengths']):
            assert all(x[k]==y[k] for k in x if k!='positive_tokens')
            assert 0<x['positive_tokens']<512 and 0<y['positive_tokens']<512 and 0<x['negative_tokens']<512
            assert 10*abs(x['positive_tokens']-x['negative_tokens'])<=x['negative_tokens']
    for path in ROOT.glob('results/*/training-summary.json'):
        d=read(path)
        for arm in ARMS:
            s=d['arms'][arm]
            fixed=read(registration)['arms'][arm]
            assert s['optimizer_updates']==fixed['registered_updates'] and s['input_tokens']==fixed['input_tokens']
            assert s['supervised_tokens']==fixed['supervised_tokens'] and s['adapter_tensors']==992 and s['adapter_parameters']==58363904
            assert s['independent_restore'] and s['greedy_reload_matches'] and s['private_adapter_sha256']
            with (path.parent/(arm+'-updates.csv')).open(newline='') as f:
                steps=list(csv.DictReader(f))
            assert len(steps)==s['optimizer_updates'] and all(math.isfinite(float(v['objective'])) for v in steps)
        assert d['arms']['local']['private_adapter_sha256']!=d['arms']['reference']['private_adapter_sha256']
        assert d['official_final_accesses']==0
    for path in ROOT.glob('results/*/paired-scores.csv'):
        with path.open(newline='') as f:
            rows=list(csv.DictReader(f))
        p,g=development(rows,design['development']['function_gate'])
        outcome=read(path.parent/'summary.json')
        assert outcome['panels']==p and outcome['passes_function_thresholds']==g and outcome['primary_gate_passed']==g['083']
        assert outcome['new_model_calls']==96 and outcome['native_replays_of_new_answers']==192
        assert outcome['restored_base_and_parent_controls']==96 and outcome['official_final_accesses']==0
        assert outcome['individual_cases_passed']=={m:sum(int(r['passed_cases']) for r in rows if r['model']==m) for m in MODELS}
    probe=ROOT/'training-probe-design.json'
    if probe.exists():
        s=read(probe)
        assert s['physical_control_passes']=={'parent':0,'local':8,'reference':8} and s['expected_source_problems']==8
        assert s['native_cases']==60 and s['additional_cases']==2391 and s['split']=='training'
        assert s['new_training_probe_calls_at_registration']==s['optimizer_updates']==s['official_final_accesses']==0
    for path in ROOT.glob('results/*/free-generation.csv'):
        with path.open(newline='') as f:
            rows=list(csv.DictReader(f))
        summary=read(path.parent/'summary.json')
        assert len(rows)==24 and summary['new_model_calls']==16 and summary['existing_parent_answers']==8
        assert summary['optimizer_updates']==summary['official_final_accesses']==0
        for m in ('065','083','083ref'):
            selected=[r for r in rows if r['model']==m]
            assert {int(r['slot']) for r in selected}==set(range(1,9)) and len(selected)==8
            stats={'tasks':8,'native_pass':sum(r['native']=='pass' for r in selected),
                   'at_limit':sum(r['hit_limit']=='True' for r in selected),
                   'disagreements':sum(r['replay_agrees']=='False' for r in selected),'full':0}
            for row in selected:
                full=(row['native']=='pass' and row['replay_agrees']=='True' and row['aux_status']=='scored'
                      and int(row['aux_passed'])==int(row['aux_cases']))
                assert full==(row['full']=='True')
                stats['full']+=int(full)
            assert summary['models'][m]==stats
    for path in ROOT.glob('results/*/repair-components.csv'):
        from itertools import combinations
        with path.open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        for slot in range(1, 9):
            observations = [r for r in rows if int(r['slot']) == slot]
            blocks = int(observations[0]['blocks'])
            subsets = {subset for n in range(blocks + 1) for subset in combinations(range(1, blocks + 1), n)}
            measured = {}
            for r in observations:
                selected = tuple(int(i) for i in r['included'].split('+') if i)
                assert int(r['blocks']) == blocks and selected not in measured
                full = (r['stable'] == 'True' and r['native'] == 'pass' and r['extra_status'] == 'scored'
                        and int(r['extra_passed']) == int(r['extra_cases']))
                assert full == (r['full'] == 'True')
                measured[selected] = full
            assert measured.keys() == subsets and not measured[()] and measured[tuple(range(1, blocks + 1))]
        assert {int(r['slot']) for r in rows} == set(range(1, 9))


if __name__=='__main__':
    validate()
    print('Verified the registered matched programs, training evidence and available paired evaluations.')
