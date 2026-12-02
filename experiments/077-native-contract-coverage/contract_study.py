"""Check the same generated program on the original suite and the contract's extra cases."""
from pathlib import Path
import gzip
import json
import os
import time

from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import atomic_json, identity_digest, utc
from one_gpu_lm.evaluation.sandbox import Sandbox, extract_code
from grade_multisource_teacher import physical_check
import recorded_073 as generation


MODELS=('base','065','076')


def initialize():
    generation.MODELS=MODELS
    generation.key=lambda model,slot:f'contract-077-{model}-{slot:03d}'


def generate(cfg):
    initialize()
    return generation.run(cfg)


def setup(cfg):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or os.environ.get('HF_HUB_OFFLINE')!='1':
        raise ValueError('Use the offline CPU executor')
    os.nice(8)
    fixture=Path(cfg['fixtures']);prompts=Path(cfg['prompts']);design=cfg['design']
    if sha256(fixture)!=design['fixtures_sha256'] or sha256(prompts)!=design['inputs_sha256']:
        raise ValueError('Private inputs changed')
    bank=json.loads(gzip.decompress(fixture.read_bytes()));qs=json.loads(gzip.decompress(prompts.read_bytes()))
    if any((q['slot'],q['prompt'],q['group'],q['language'])!=(i,t['extended']['prompt'],t['group'],t['extended']['language'])
           for i,(q,t) in enumerate(zip(qs,bank,strict=True),1)):
        raise ValueError('Use the registered questions in order')
    executor=Path(cfg['executor'])
    if sha256(executor)!=cfg['executor_sha256']:raise ValueError('Native executor changed')
    run=generation.read(executor);node=Path(run['function_node_path'])
    if sha256(node)!=run['function_node_sha256'] or sha256(Path(cfg['jest_archive']))!=cfg['jest_sha256']:
        raise ValueError('Native Node or Jest runtime changed')
    modules=Path(cfg['native_cache'])/'jest/node_modules'
    if generation.read(modules/'jest/package.json')['version']!='30.2.0':raise ValueError('Use the admitted Jest runtime')
    plain=Sandbox(node,virtual_memory_gib=3,process_limit=1024)
    js=Sandbox(node,virtual_memory_gib=3,process_limit=1024,readonly_mounts=[(modules,'/node_modules')],
               environment={'HOME':'/tmp','TMPDIR':'/tmp','CI':'1'})
    return qs,bank,{'python':plain,'javascript':js,'cpp':plain}


def score_pair(t,code,boxes,out):
    verdict={}
    for suite in ('original','extended'):
        b=t[suite];key=b['id']
        q={'cohort':'new_sources','language':b['language'],'key':key}
        checked=physical_check(q,code,{key:b},{},None,boxes,None,None,{key:t[suite+'_cases']},out) if code else {'passed':False,'reason':'empty_program'}
        verdict[suite]={k:checked[k] for k in ('passed','reason','assertions') if k in checked}
    return verdict


def fixture_smoke(cfg):
    qs,bank,boxes=setup(cfg)
    out=Path(cfg['grader_directory']);out.mkdir(parents=True,exist_ok=True)
    state={'phase':'checking','records':[],'dropped':[],'model_generations':0,'optimizer_updates':0,'final_test_accesses':0}
    for q,t in zip(qs,bank,strict=True):
        good=score_pair(t,t['extended']['target'],boxes,out)
        wrong=score_pair(t,t['extended']['wrong_control'],boxes,out)
        if (not all(good[s]['passed'] and good[s]['assertions']==t[s+'_cases'] for s in ('original','extended'))
                or wrong['extended']['passed'] or t['group']=='repair' and not wrong['original']['passed']):
            raise ValueError('Inspect mismatching native positive or negative control at training slot '+str(q['slot']))
        state['records'].append({'slot':q['slot'],'group':q['group'],'language':q['language'],'positive':good,'negative':wrong})
        atomic_json(out/'status.json',state)
    state.update(phase='complete',finished_utc=utc())
    atomic_json(out/'status.json',state)


def grade(cfg):
    initialize()
    qs,bank,boxes=setup(cfg)
    gpu=Path(cfg['run']);out=Path(cfg['grader_directory']);private=out/'private';private.mkdir(parents=True,mode=0o700,exist_ok=True)
    state={'phase':'grading','started_utc':utc(),'records':[],'dropped':[],'design_sha256':cfg['design_sha256'],
           'optimizer_updates':0,'model_generations':0,'final_test_accesses':0}
    atomic_json(out/'status.json',state)
    prefix={};payload={}
    for model in MODELS:
        for q,t in zip(qs,bank,strict=True):
            slot=q['slot']; cf=generation.claim_path(gpu,model,slot)
            while not cf.is_file():
                p=gpu/'status.json'
                if p.is_file() and generation.read(p)['phase'] in ('failed','complete'):
                    raise RuntimeError('Missing actual generation claim')
                time.sleep(4)
            claim=generation.read(cf);response,j=generation.response_from(gpu,claim['directory'],model,q,cfg['design'])
            if identity_digest(response)!=claim['result_sha256'] or j['payload_sha256']!=claim['payload_sha256']:
                raise ValueError('The recovered physical response does not match its claim')
            if prefix.setdefault(slot,response['input_tokens_sha256'])!=response['input_tokens_sha256'] or payload.setdefault(slot,j['payload_sha256'])!=j['payload_sha256']:
                raise ValueError('Require matching prompts and model tokens across all three arms')
            dest=private/(model+'-'+str(slot)+'.json')
            if dest.exists():
                receipt=generation.read(dest)
                if receipt['claim_sha256']!=sha256(cf) or receipt['code_sha256']!=identity_digest(extract_code(response['text'])):
                    raise ValueError('Saved native observations changed')
            else:
                code=extract_code(response['text'])
                first=score_pair(t,code,boxes,out)
                second=score_pair(t,code,boxes,out) if any(v['passed'] for v in first.values()) else None
                receipt={'claim_sha256':sha256(cf),'code_sha256':identity_digest(code),'code':code,'first':first,'second':second}
                atomic_json(dest,receipt)
            a,b=receipt['first'],receipt['second']
            stable=b==a if b is not None else None
            row={'model':model,'slot':slot,'language':q['language'],'group':q['group'],'original_pass':a['original']['passed'],
                 'extended_pass':a['extended']['passed'],'original_reason':a['original']['reason'],'extended_reason':a['extended']['reason'],
                 'rechecked':b is not None,'repeat_agrees':stable,'input_tokens':response['input_tokens'],'output_tokens':response['generated_tokens'],
                 'generation_seconds':response['seconds'],'hit_generation_limit':response['hit_generation_limit'],'native_receipt_sha256':sha256(dest),
                 'input_tokens_sha256':response['input_tokens_sha256'],'payload_sha256':j['payload_sha256']}
            state['records'].append(row);atomic_json(out/'status.json',state)
    state.update(phase='complete',finished_utc=utc(),matched_tasks=len(prefix))
    atomic_json(out/'status.json',state)
