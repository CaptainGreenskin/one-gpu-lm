"""Verify the registered training inputs, label accounting and any published outcomes."""
import csv
from hashlib import sha256
import json
from pathlib import Path


ROOT=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def validate():
    design=read(ROOT/'design.json')
    assert design['parent']=='065' and design['epochs']==2 and design['recipe']['records_per_update']==4
    assert design['development']['function_gate']=={'existing':17,'fresh':7}
    assert design['development']['calls_per_function']==1 and design['development']['max_output_tokens']==512
    assert design['development']['max_input_tokens']==8192
    assert design['updates']==design['corrections']*design['epochs'] and design['total_records']==4*design['updates']
    assert design['optimizer_updates_at_registration']==design['official_final_accesses']==0
    for path,h in design['reused_code_sha256'].items():
        assert sha256((ROOT.parents[1]/path).read_bytes()).hexdigest()==h
    freeze=ROOT/'training-registration.json'
    if freeze.exists():
        bound=read(freeze)
        assert bound['registered_updates']==design['updates'] and bound['training_records']==design['total_records']
        counts=bound['tokens_by_label_mode']
        assert set(counts)=={'whole','edit','retain','action'} and 0<counts['edit']<=counts['whole']
        assert sum(counts.values())==bound['supervised_tokens']<=bound['input_tokens']
    for result in ROOT.glob('results/*/training-evidence.json'):
        data=read(result)
        with (result.parent/'records.csv').open(newline='') as stream:
            rows=list(csv.DictReader(stream))
        assert len(rows)==design['total_records']==data['metrics']['action_records_consumed']
        assert [r['label_mode'] for r in rows]==['whole','edit','retain','action']*design['updates']
        assert sum(int(r['tokens']) for r in rows)==data['metrics']['input_tokens']==read(freeze)['input_tokens']
        assert sum(int(r['supervised_tokens']) for r in rows)==data['metrics']['supervised_tokens']==read(freeze)['supervised_tokens']
        assert data['metrics']['saved_reload_greedy_ids_equal'] and not data['final_test_opened']
    for result in ROOT.glob('results/*/paired-scores.csv'):
        with result.open(newline='') as stream:
            records=list(csv.DictReader(stream))
        data=read(result.parent/'summary.json')
        group=lambda s:s if s in ('fresh','transfer') else 'existing'
        models=('base','065','083','085')
        passed={g:{m:0 for m in models} for g in ('existing','fresh','transfer')}
        seen=set()
        for row in records:
            key=row['suite'],row['slot'],row['model']
            assert key not in seen
            seen.add(key)
            passed[group(row['suite'])][row['model']]+=int(row['passed']==row['native_replay_agrees']=='True')
        assert len(records)==192 and all(sum(r['model']==m for r in records)==48 for m in models)
        assert passed==data['passed'] and data['new_model_calls']==48 and data['new_native_replays']==96
        assert data['function_gate_passed']==(passed['existing']['085']>=17 and passed['fresh']['085']>=7)
        assert data['official_final_accesses']==0
    for result in ROOT.glob('results/*/program-outcomes.csv'):
        with result.open(newline='') as stream:
            rows=list(csv.DictReader(stream))
        measured=read(result.parent/'summary.json')
        assert len(rows)==measured['new_model_calls']==15 and measured['native_replays']==30
        for group,size in measured['cohorts'].items():
            part=[r for r in rows if r['cohort']==group]
            assert len(part)==size and {int(r['slot']) for r in part}==set(range(1,size+1))
            assert measured['085_passed'][group]==sum(r['all_checks_passed']==r['replay_agrees']=='True' for r in part)
            assert measured['065_passed'][group]==0
        assert measured['official_final_accesses']==measured['optimizer_updates']==0


if __name__=='__main__':
    validate()
    print('Verified the registered correction schedule and all available measured outcomes.')
