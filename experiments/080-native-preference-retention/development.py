"""Evaluate the single final 080 adapter with the exact 078 source-only function requests."""
import gzip
import json
from pathlib import Path
import time

import format_study as baseline
from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import atomic_json, identity_digest, utc
from one_gpu_lm.evaluation.sandbox import extract_code

MODEL='080'
generation=baseline.generation


def panel(questions, model):
    if model!=MODEL:
        raise ValueError('Use the independently restored 080 candidate')
    return [q for q in questions if q['condition']=='code_only']


def configure():
    generation.MODELS=(MODEL,)
    generation.key=lambda model,slot:f'retention-080-{model}-{slot:03d}'
    generation.expected_tasks=panel


def generate(config):
    configure()
    generation.run(config)


def grade(config):
    configure()
    _,complete,tasks,sandbox=baseline.fixtures(config)
    questions=panel(complete,MODEL)
    if len({(q['group'],q['fixture_slot']) for q in questions})!=len(questions) or len(questions)!=48:
        raise ValueError('Expected the original 48 distinct source-only development requests')
    gpu,folder=Path(config['run']),Path(config['grader_directory'])
    private=folder/'private'
    private.mkdir(mode=0o700,parents=True,exist_ok=True)
    state={'phase':'grading','started_utc':utc(),'records':[],'dropped':[],'model_generations':0,'optimizer_updates':0,
           'final_test_accesses':0,'design_sha256':config['design_sha256']}
    atomic_json(folder/'status.json',state)
    for q in questions:
        slot=q['slot']
        suite,number=q['group'],q['fixture_slot']
        task=tasks[suite,number]
        path=generation.claim_path(gpu,MODEL,slot)
        while not path.is_file():
            status=gpu/'status.json'
            if status.is_file() and generation.read(status)['phase'] in ('complete','failed'):
                raise RuntimeError('Generation closed with an unaccounted development request')
            time.sleep(3)
        claim=generation.read(path)
        y,j=generation.response_from(gpu,claim['directory'],MODEL,q,config['design'])
        if identity_digest(y)!=claim['result_sha256'] or j['payload_sha256']!=claim['payload_sha256']:
            raise ValueError('Candidate serving receipt changed')
        cache=private/f'{MODEL}-{slot:03d}.json'
        code=extract_code(y['text'])
        if not cache.exists():
            atomic_json(cache,{'claim_sha256':sha256(path),'code_sha256':identity_digest(code),
                              'first':sandbox.score(task,code),'again':sandbox.score(task,code)})
        n=generation.read(cache)
        if n['claim_sha256']!=sha256(path) or n['code_sha256']!=identity_digest(code):
            raise ValueError('Resume the original scored answer')
        row=baseline.receipt(task,suite,number,MODEL,'code_only',y,j,n['first'],'new')
        row.update(native_replay_agrees=n['first']==n['again'],native_receipt_sha256=sha256(cache))
        state['records'].append(row)
        atomic_json(folder/'status.json',state)
    state.update(phase='complete',finished_utc=utc())
    atomic_json(folder/'status.json',state)


def private_answers(config):
    configure()
    questions=json.loads(gzip.decompress(Path(config['prompts']).read_bytes()))
    gpu,folder=Path(config['run']),Path(config['grader_directory'])
    result=[]
    for q,r in zip(panel(questions,MODEL),generation.read(folder/'status.json')['records'],strict=True):
        slot=q['slot']
        path=generation.claim_path(gpu,MODEL,slot)
        claim=generation.read(path)
        y,j=generation.response_from(gpu,claim['directory'],MODEL,q,config['design'])
        cache=folder/'private'/f'{MODEL}-{slot:03d}.json'
        n=generation.read(cache)
        if (r['suite'],r['slot'],r['model'])!=(q['group'],q['fixture_slot'],MODEL) or not (
                r['response_sha256']==claim['result_sha256']==identity_digest(y) and r['native_receipt_sha256']==sha256(cache)
                and n['claim_sha256']==sha256(path) and r['code_sha256']==n['code_sha256']==identity_digest(extract_code(y['text']))
                and r['payload_sha256']==j['payload_sha256']==claim['payload_sha256']
                and r['native_replay_agrees']==(n['first']==n['again'])):
            raise ValueError('Bind every native verdict to its original served program')
        result.append({'model':MODEL,'request_slot':slot,'claim':claim,'response':y,'native':n})
    return result
