"""Check the single registered composition and recompute the paired development decisions."""
import csv
from hashlib import sha256
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MODELS = ('base', '085', '088', '092')
SIZES = {'existing': 27, 'fresh': 9, 'transfer': 12}


def read(path):
    return json.loads(path.read_bytes())


def parent_groups(records):
    scores = {(row['suite'], row['slot'], row['model']): row['passed'] == 'True' for row in records}
    output = []
    for group in SIZES:
        tasks = {(s, i) for s, i, _ in scores if (s if s in ('fresh', 'transfer') else 'existing') == group}
        groups = [(False, False, 'neither'), (True, False, '085_only'),
                  (False, True, '088_only'), (True, True, 'both')]
        for left, right, label in groups:
            matching = [(s, i) for s, i in tasks if scores[s, i, '085'] == left and scores[s, i, '088'] == right]
            output.append({'group': group, 'parents_passing': label, 'tasks': len(matching),
                           'midpoint_passed': sum(scores[s, i, '092'] for s, i in matching)})
    return output


def validate():
    design = read(ROOT/'design.json')
    assert design['coefficients'] == [0.5, 0.5] and design['rank'] == 8
    assert design['optimizer_updates'] == design['model_calls_at_registration'] == design['official_final_accesses'] == 0
    assert design['development']['function_gate'] == {'existing': 17, 'fresh': 7}
    assert design['development']['matched_controls'] == list(MODELS[:3])
    assert design['development']['calls_per_model_per_input'] == 1
    assert design['development']['output_tokens'] == 512 and design['development']['input_tokens'] == 8192
    assert [p['experiment'][:3] for p in design['parents']] == ['085','088']
    assert design['parents'][0]['shared_parent'] == design['parents'][1]['shared_parent']
    hashes = [p['adapter_files_sha256'] for p in design['parents']] + [design['adapter_files_sha256']]
    assert len({h['adapter_config.json'] for h in hashes}) == 1
    assert len({h['adapter_model.safetensors'] for h in hashes}) == 3
    assert design['rebuilds_with_identical_bytes'] == 2
    geometry = design['geometry']
    assert geometry['modules'] == 496 and geometry['rank'] == 8
    assert geometry['endpoint_gap_over_midpoint_norm'] > 0
    assert math.isclose(geometry['optimal_rank_loss_over_midpoint_norm'],geometry['stored_f32_error_over_midpoint_norm'],rel_tol=.001)
    assert sha256((ROOT/'compose.py').read_bytes()).hexdigest() == design['composition_source_sha256']
    handoff = ROOT/'function-development.json'
    if handoff.exists():
        staged = read(handoff)
        assert staged['requests'] == {'092':48} and staged['adapter_files_sha256']['092'] == hashes[-1]
        assert staged['restored_controls'] == 144 and staged['official_final_accesses'] == 0
        assert staged['matched_control_rows_sha256'] == design['development']['matched_control_rows_sha256']
    for path in ROOT.glob('results/*/paired-scores.csv'):
        summary = read(path.parent/'summary.json')
        with path.open(newline='') as f:
            records = list(csv.DictReader(f))
        scores = {(r['suite'],r['slot'],r['model']):r for r in records}
        tasks = {(s,i) for s,i,_ in scores}
        assert len(tasks)==48 and len(records)==len(scores)==192
        assert set(scores) == {(s,i,m) for s,i in tasks for m in MODELS}
        for suite,slot in tasks:
            arms=[scores[suite,slot,m] for m in MODELS]
            assert all(row['native_replay_agrees']=='True' for row in arms)
            assert len({(row['input_tokens'],row['language'],row['cases']) for row in arms})==1
        for group,n in SIZES.items():
            cases={(s,i) for s,i in tasks if (s if s in ('fresh','transfer') else 'existing')==group}
            assert len(cases)==n
            solved={m:{(s,i) for s,i in cases if scores[s,i,m]['passed']=='True'} for m in MODELS}
            for m in MODELS:
                assert len(solved[m])==summary['passed'][group][m]
            for m in MODELS[:-1]:
                assert summary['candidate_vs'][group][m]=={'gains':len(solved['092']-solved[m]),'regressions':len(solved[m]-solved['092'])}
        passes = summary['passed']
        assert summary['function_gate_passed'] == (passes['existing']['092']>=17 and passes['fresh']['092']>=7)
        assert summary['new_model_calls']==48 and summary['new_native_replays']==96 and summary['restored_control_answers']==144
        assert summary['official_final_accesses']==0 and not summary['weights_public']
        agreement = path.parent/'parent-agreement.csv'
        if agreement.is_file():
            with agreement.open(newline='') as stream:
                actual = list(csv.DictReader(stream))
            calculated = parent_groups(records)
            assert actual == [{k: str(v) for k, v in r.items()} for r in calculated]
            for group, size in SIZES.items():
                cohort = [r for r in calculated if r['group'] == group]
                assert sum(r['tasks'] for r in cohort) == size
                assert sum(r['midpoint_passed'] for r in cohort) == passes[group]['092']


if __name__=='__main__':
    validate()
    print('Verified the fixed sibling midpoint and available paired development results.')
