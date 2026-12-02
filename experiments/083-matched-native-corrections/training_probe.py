"""Replay original training prompts and test newly generated programs in the isolated native grader."""
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import sleep

import contract_study
from error_study import verdict
import recorded_073 as generation
from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import atomic_json, identity_digest, utc
from one_gpu_lm.evaluation.sandbox import extract_code

MODELS=('083','083ref')


def configure():
    generation.MODELS=MODELS
    generation.expected_tasks=lambda tasks,model:tasks
    generation.key=lambda model,slot:f'matched083-training-{model}-{slot:03d}'


def generate(cfg):
    configure()
    generation.run(cfg)


def independent(box,entry,program,root):
    language=entry['extended']['language']; extra=entry['extra']
    if language=='python':
        (root/'candidate.py').write_text(program)
        (root/'slot.txt').write_text(str(entry['source_slot']))
        result=box.execute(root,['/usr/bin/python3','-B','-I','-c',extra['runner']],timeout=15)
        if not result['ok']:return {'status':result['reason']}
        try:
            score=json.loads(result['stdout'])
            got,total=score['passed'],score['cases']
            if type(got) is not int or total!=entry['additional_checks'] or not 0<=got<=total:raise ValueError
        except (KeyError,TypeError,ValueError):
            return {'status':'invalid_output'}
        return {'status':'scored','passed':got,'cases':total}
    if language=='javascript':
        (root/'candidate.mjs').write_text(program)
        (root/'probe.mjs').write_text(extra['runner'])
        result=box.execute(root,['/node','--jitless','probe.mjs'],timeout=25,node=True)
        if not result['ok']:return {'status':result['reason']}
        try:
            got=json.loads(result['stdout'])
            if not isinstance(got,list) or len(got)!=len(extra['expected']):raise ValueError
            ok=sum(type(a) is int and a==b for a,b in zip(got,extra['expected'],strict=True))
        except (TypeError,ValueError):
            return {'status':'invalid_output'}
        return {'status':'scored','passed':ok,'cases':len(got)}
    if language!='cpp':raise ValueError('Unregistered independent runner')
    (root/'candidate.hpp').write_text(program)
    (root/'main.cpp').write_text(extra['runner'])
    built=box.execute(root,['/usr/bin/g++','-std=c++17','-pedantic-errors','-O0','main.cpp','-o','probe'],timeout=25)
    if not built['ok']:return {'status':'compile_error' if built['reason']=='runtime_error' else built['reason']}
    result=box.execute(root,['/work/probe'],stdin=extra['stdin'],timeout=15)
    if not result['ok']:return {'status':result['reason']}
    try:
        got=[int(x) for x in result['stdout'].splitlines()]
        if len(got)!=len(extra['expected']):raise ValueError
    except ValueError:
        return {'status':'invalid_output'}
    return {'status':'scored','passed':sum(a==b for a,b in zip(got,extra['expected'],strict=True)),'cases':len(got)}


def run_program(entry,program,boxes,work):
    output=[]
    for _ in range(2):
        with TemporaryDirectory(dir=work) as tmp:
            root=Path(tmp)
            orig=verdict(entry['extended'],program,entry['native_cases'],boxes,root)
            extra=independent(boxes[entry['extended']['language']],entry,program,root)
            output.append({'native':orig,'additional':extra})
    return output


def full(result,entry):
    ref=result[0]
    return (ref==result[1] and ref['native']=={'outcome':'pass','assertions':entry['native_cases']} and
            ref['additional']=={'status':'scored','passed':entry['additional_checks'],'cases':entry['additional_checks']})


def check_controls(cfg):
    _,bank,boxes=contract_study.setup(cfg)
    root=Path(cfg['grader_directory']);root.mkdir(exist_ok=True,parents=True)
    rows=[]
    for i,entry in enumerate(bank,1):
        if entry['extended']['split']!='training':raise ValueError('Training probes require a training source')
        for label in ('parent','local','reference'):
            v=run_program(entry,extract_code(entry['controls'][label]),boxes,root)
            if v[0]!=v[1] or full(v,entry)!=(label!='parent'):
                raise ValueError('A source control disagrees with the independently verified pair')
            if label=='parent' and v[0]['native']!=entry['parent_verdict']:
                raise ValueError('The original measured 065 failure changed')
            rows.append({'slot':i,'arm':label,'full':full(v,entry),'verdict':v[0]})
    atomic_json(root/'status.json',{'phase':'complete','records':rows,'model_calls':0,'optimizer_updates':0,'official_final_accesses':0})


def grade(cfg):
    configure()
    questions,bank,boxes=contract_study.setup(cfg)
    if len(bank)!=8 or any(x['extended']['split']!='training' for x in bank):raise ValueError('Require the eight training-only inputs')
    root=Path(cfg['grader_directory']);gpu=Path(cfg['run']);priv=root/'private';priv.mkdir(mode=0o700,parents=True,exist_ok=True)
    state={'phase':'grading','records':[],'dropped':[],'started_utc':utc(),'design_sha256':cfg['design_sha256'],
           'model_generations':0,'optimizer_updates':0,'final_test_accesses':0}
    atomic_json(root/'status.json',state)
    for model in MODELS:
        for q,f in zip(questions,bank,strict=True):
            slot=q['slot'];p=generation.claim_path(gpu,model,slot)
            while not p.is_file():
                st=gpu/'status.json'
                if st.exists() and generation.read(st)['phase'] in ('complete','failed'):raise RuntimeError('Missing original generation claim')
                sleep(3)
            claim=generation.read(p)
            y,j=generation.response_from(gpu,claim['directory'],model,q,cfg['design'])
            if not (identity_digest(y)==claim['result_sha256'] and j['payload_sha256']==claim['payload_sha256']==f['original_payload_sha256']
                    and y['input_tokens_sha256']==f['prefix_sha256']):raise ValueError('The exact original serving input changed')
            code=extract_code(y['text']);cache=priv/f'{model}-{slot:03d}.json'
            if not cache.exists():
                atomic_json(cache,{'model':model,'slot':slot,'claim_sha256':sha256(p),'code_sha256':identity_digest(code),
                                   'observations':run_program(f,code,boxes,root)})
            n=generation.read(cache)
            if n['code_sha256']!=identity_digest(code) or n['claim_sha256']!=sha256(p):raise ValueError('Different cached response')
            a,b=n['observations']
            state['records'].append({'model':model,'slot':slot,'language':f['extended']['language'],'source_study':f['source_study'],
                'source_slot':f['source_slot'],'native':a['native']['outcome'],'aux_status':a['additional']['status'],
                'aux_passed':a['additional'].get('passed'),'aux_cases':f['additional_checks'],'replay_agrees':a==b,'full':full([a,b],f),
                'tokens':len(y['ids']),'hit_limit':y['hit_generation_limit'],'input_tokens':y['input_tokens'],
                'response_sha256':claim['result_sha256'],'code_sha256':n['code_sha256'],'private_grade_sha256':sha256(cache)})
            atomic_json(root/'status.json',state)
    state.update(phase='complete',finished_utc=utc())
    atomic_json(root/'status.json',state)


def responses(cfg):
    configure()
    qs=json.loads(gzip.decompress(Path(cfg['prompts']).read_bytes()))
    result=[]
    run=Path(cfg['run']); root=Path(cfg['grader_directory'])
    for row in generation.read(root/'status.json')['records']:
        m,i=row['model'],row['slot'];q=qs[i-1]
        p=generation.claim_path(run,m,i);claim=generation.read(p)
        y,j=generation.response_from(run,claim['directory'],m,q,cfg['design'])
        point=root/'private'/f'{m}-{i:03d}.json';n=generation.read(point)
        if (sha256(point)!=row['private_grade_sha256'] or n['claim_sha256']!=sha256(p)
                or n['code_sha256']!=identity_digest(extract_code(y['text'])) or claim['result_sha256']!=identity_digest(y)
                or j['payload_sha256']!=claim['payload_sha256']):raise ValueError('Restore physical generation and native evidence')
        result.append({'row':row,'claim':claim,'response':y,'native':n})
    return result
