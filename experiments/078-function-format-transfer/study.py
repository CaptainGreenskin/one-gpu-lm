"""Replay archived development answers and grade one-call source-only and original prompts."""
import gzip
import json
import os
from pathlib import Path
import time

from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import atomic_json, identity_digest, utc
from one_gpu_lm.evaluation.sandbox import Sandbox, extract_code
from one_gpu_lm.serving.receipt_client import payload_sha256, request_identity
from one_gpu_lm.serving.request_journal import RequestJournal

import recorded_073 as generation


MODELS = ('base', '065')


def check(valid, detail):
    if not valid:
        raise ValueError(detail)


def request_key(model, slot):
    return f'format-078-{model}-{slot:03d}'


def configure_generator():
    generation.MODELS = MODELS
    generation.key = request_key


def generate(cfg):
    configure_generator()
    generation.run(cfg)


def fixtures(cfg):
    check(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.environ.get('HF_HUB_OFFLINE') == '1',
          'Use the offline native CPU grader')
    os.nice(8)
    bank, prompts = Path(cfg['fixtures']), Path(cfg['prompts'])
    design = cfg['design']
    check(sha256(bank) == design['fixtures_sha256'] and sha256(prompts) == design['inputs_sha256'],
          'Development fixtures or prompts changed')
    data = json.loads(gzip.decompress(bank.read_bytes()))
    questions = json.loads(gzip.decompress(prompts.read_bytes()))
    tasks = {(t['suite'],t['slot']):t['task'] for t in data['tasks']}
    check(len(tasks) == len(data['tasks']) == 48 and len(questions) == 60, 'Use both full development panels')
    keys = set()
    for i,q in enumerate(questions,1):
        suite, number, condition = q['group'],q['fixture_slot'],q['condition']
        task = tasks[suite,number]
        check(task['split']=='development' and task['provenance']['training_allowed'] is False
              and q['slot']==i and q['language']==task['language']
              and q['prompt']==task['prompt']+design['conditions'][condition]
              and (suite=='transfer' or condition=='code_only'), 'Only append the registered suffix')
        keys.add((suite,number,condition))
    expected={(s,i,c) for s,i in tasks for c in (('original','code_only') if s=='transfer' else ('code_only',))}
    check(keys==expected,'Every assigned request must appear once')
    executor = Path(cfg['executor'])
    check(sha256(executor)==cfg['executor_sha256'],'Use the admitted executor')
    runtime = generation.read(executor)
    node = Path(runtime['function_node_path'])
    check(sha256(node)==runtime['function_node_sha256'],'Use the admitted JavaScript executable')
    return data, questions, tasks, Sandbox(node,process_limit=1024)


def receipt(task, suite, number, model, condition, response, journal, verdict, origin):
    check(response['adapter']==(model!='base') and 0<response['input_tokens']<=8192
          and 0<=len(response['ids'])==response['generated_tokens']<=512
          and len(response['input_tokens_sha256'])==64 and not response.get('error'),
          'Check the served model and its actual input and output budgets')
    check(verdict['cases']==len(task['cases']) and verdict['passed']==(verdict['passed_cases']==verdict['cases']),
          'Require a verdict for the entire requested function')
    return {'suite':suite,'slot':number,'model':model,'condition':condition,'language':task['language'],
            'source':origin,'cases':verdict['cases'],'passed':verdict['passed'],'passed_cases':verdict['passed_cases'],
            'reason':verdict['reason'],'input_tokens':response['input_tokens'],'output_tokens':response['generated_tokens'],
            'generation_seconds':response.get('seconds'),'input_tokens_sha256':response['input_tokens_sha256'],
            'payload_sha256':journal['payload_sha256'],'response_sha256':identity_digest(response),
            'code_sha256':identity_digest(extract_code(response['text']))}


def history(cfg):
    data, _, tasks, sandbox = fixtures(cfg)
    folder=Path(cfg['grader_directory'])
    records=[]
    progress={'phase':'checking','started_utc':utc(),'records':records,'dropped':[],'model_generations':0,
              'optimizer_updates':0,'final_test_accesses':0}
    atomic_json(folder/'status.json',progress)
    prefix={}
    for entry in data['historical']:
        model, suite, slot = entry['model'],entry['suite'],entry['slot']
        task=tasks[suite,slot]
        backend=Path(entry['run'])/'private/backends'/entry['backend']
        h=generation.read(backend/'served-artifact.json')
        d=cfg['design']
        weights={k:v for k,v in d['adapter_files_sha256'].get(model,{}).items() if k.endswith('.safetensors')}
        check((h['model_id'],h['revision'],h['profile_sha256'])==(d['model_id'],d['revision'],d['evaluation_profile_sha256'])
              and h['adapter']==(model!='base') and h['adapter_sha256']==weights,'Match the real original model')
        j=RequestJournal(backend/'requests').status(request_identity(entry['key'],1))
        check(j['state']=='completed' and not j['unknown_generation_cost']
              and j['payload_sha256']==payload_sha256(generation.payload(task)),'Match the original unmodified user request')
        y=j['result']
        v=sandbox.score(task,extract_code(y['text']))
        r=receipt(task,suite,slot,model,'original',y,j,v,'archive')
        check(all(r[k]==val for k,val in entry['expected'].items()),'Reproduce the original published native result')
        matched=(r['payload_sha256'],r['input_tokens_sha256'])
        check(prefix.setdefault((suite,slot),matched)==matched,'Both models saw identical original inputs')
        records.append(r)
        atomic_json(folder/'status.json',progress)
    check(len(records)==72 and len(prefix)==36,'Recover all original base and candidate answers')
    progress.update(phase='complete',finished_utc=utc())
    atomic_json(folder/'status.json',progress)


def grade(cfg):
    configure_generator()
    _,questions,tasks,sandbox = fixtures(cfg)
    gpu,folder=Path(cfg['run']),Path(cfg['grader_directory'])
    local=folder/'private'
    local.mkdir(mode=0o700,parents=True,exist_ok=True)
    records=[]
    state={'phase':'grading','started_utc':utc(),'records':records,'dropped':[],'model_generations':0,
           'design_sha256':cfg['design_sha256'],'optimizer_updates':0,'final_test_accesses':0}
    atomic_json(folder/'status.json',state)
    prefixes={}
    for model in MODELS:
        for q in questions:
            i=q['slot']
            suite,number,condition=q['group'],q['fixture_slot'],q['condition']
            task=tasks[suite,number]
            path=generation.claim_path(gpu,model,i)
            while not path.is_file():
                status=gpu/'status.json'
                if status.is_file() and generation.read(status)['phase'] in ('complete','failed'):
                    raise RuntimeError('Missing physical generation claim')
                time.sleep(3)
            claim=generation.read(path)
            y,j=generation.response_from(gpu,claim['directory'],model,q,cfg['design'])
            check(identity_digest(y)==claim['result_sha256'] and j['payload_sha256']==claim['payload_sha256'],
                  'Keep the actual single model answer')
            key=(suite,number,condition)
            matched=(j['payload_sha256'],y['input_tokens_sha256'])
            check(prefixes.setdefault(key,matched)==matched,'Require matching native inputs across models within each format')
            cache=local/f'{model}-{i:03d}.json'
            if cache.exists():
                saved=generation.read(cache)
            else:
                code=extract_code(y['text'])
                first=sandbox.score(task,code)
                again=sandbox.score(task,code)
                saved={'claim_sha256':sha256(path),'code_sha256':identity_digest(code),'first':first,'again':again}
                atomic_json(cache,saved)
            check(saved['claim_sha256']==sha256(path) and saved['code_sha256']==identity_digest(extract_code(y['text'])),
                  'A resumed grader must use exactly the original output')
            r=receipt(task,suite,number,model,condition,y,j,saved['first'],'new')
            r.update(native_replay_agrees=saved['first']==saved['again'],native_receipt_sha256=sha256(cache))
            records.append(r)
            atomic_json(folder/'status.json',state)
    check(len(records)==120 and len(prefixes)==60,'Account for all newly sampled arms')
    state.update(phase='complete',finished_utc=utc())
    atomic_json(folder/'status.json',state)
