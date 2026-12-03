"""Reproduce pass variation across the four ten-update children of the same 091 weights."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
SIBLINGS=('094','095','097','098')
MODELS=('base','091',*SIBLINGS)
BINDING=('inputs_sha256','fixtures_sha256','evaluation_profile_sha256','condition','calls_per_function','max_input_tokens','max_output_tokens','model_id','revision')
TRAINING=('parent_checkpoint','parent_integrity_sha256','parent_adapter_sha256','updates','total_records','recipe')


def read(path):
    return json.loads(path.read_bytes())


def compare():
    by_task={}
    training=None
    decoding=None
    source_digests={}
    for model in SIBLINGS:
        (experiment,)=HERE.parent.glob(model+'-*')
        design=read(experiment/'design.json')
        run=read(experiment/'function-development.json')
        assert design['updates']==10 and design['total_records']==40 and run['requests']=={model:48}
        params={k:design[k] for k in TRAINING}
        protocol={k:run[k] for k in BINDING}
        if training is None:
            training,decoding=params,protocol
        assert training==params and decoding==protocol
        (path,)=(experiment/'results').glob('*function-development/paired-scores.csv')
        source_digests[model]=sha256(path.read_bytes()).hexdigest()
        with path.open(newline='') as f:
            rows=list(csv.DictReader(f))
        candidate=[r for r in rows if r['model']==model]
        assert len(candidate)==48 and len({(r['suite'],r['slot']) for r in candidate})==48
        for r in rows:
            m=r['model']
            if m not in ('base','091',model):
                continue
            key=(r['suite'],int(r['slot']))
            identity=(r['language'],r['source'],r['condition'],int(r['cases']),int(r['input_tokens']))
            assert r['passed'] in ('True','False') and r['native_replay_agrees']=='True'
            values=(r['passed']=='True',int(r['passed_cases']),r['reason'],int(r['output_tokens']))
            entry=by_task.setdefault(key,{'input':identity,'outputs':{}})
            assert entry['input']==identity
            assert entry['outputs'].setdefault(m,values)==values
    assert len(by_task)==48 and all(set(v['outputs'])==set(MODELS) for v in by_task.values())
    groups={}
    fresh=[]
    for group in ('existing','fresh','transfer'):
        tasks=[(key,t) for key,t in sorted(by_task.items()) if (key[0] if key[0] in ('fresh','transfer') else 'existing')==group]
        solved={m:sum(t['outputs'][m][0] for _,t in tasks) for m in MODELS}
        counts=Counter(sum(t['outputs'][m][0] for m in SIBLINGS) for _,t in tasks)
        groups[group]={'tasks':len(tasks),'passed':solved,'number_of_siblings_passing':{str(i):counts[i] for i in range(5)}}
        if group=='fresh':
            fresh=[{'slot':key[1],'language':t['input'][0],**{m:t['outputs'][m][0] for m in MODELS}} for key,t in tasks]
    assert [groups[k]['tasks'] for k in groups]==[27,9,12]
    return {'siblings':list(SIBLINGS),'source_table_sha256':source_digests,'parent_integrity_sha256':training['parent_integrity_sha256'],
            'inputs_sha256':decoding['inputs_sha256'],'fixture_sha256':decoding['fixtures_sha256'],'groups':groups,'fresh':fresh,
            'additional_model_generations':0,'official_final_accesses':0}


if __name__=='__main__':
    report=compare()
    if (HERE/'sibling-comparison.json').exists():
        assert read(HERE/'sibling-comparison.json')==report
    print(json.dumps(report,indent=2))
