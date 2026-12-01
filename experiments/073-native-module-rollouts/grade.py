"""Grade completed generation receipts on CPU with the original offline native suites."""
import gzip
import importlib.util
import json
import os
from pathlib import Path
import time
from xml.etree.ElementTree import ParseError

from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import atomic_json, identity_digest, utc
from one_gpu_lm.evaluation.sandbox import Sandbox, extract_code
from generate import claim_path, expected_tasks, read, response_from
from protocol import MODELS, inspect_outcome


def run(config):
    os.umask(0o077)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Use a CPU-only grader')
    os.nice(6)
    design = config['design']
    checker = Path(config['native_checker'])
    if sha256(checker) != design['native_checker_sha256']:
        raise ValueError('The native grader differs from the registered upstream runner')
    spec = importlib.util.spec_from_file_location('native_module_checker',checker)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path, prompts = Path(config['fixtures']), Path(config['prompts'])
    if sha256(path)!=design['fixtures_sha256'] or sha256(prompts)!=design['inputs_sha256']:
        raise ValueError('Grade only the registered native modules')
    bank = json.loads(gzip.decompress(path.read_bytes()))
    tasks = json.loads(gzip.decompress(prompts.read_bytes()))
    by_slot={t['slot']:t for t in bank['tasks']}
    if set(by_slot)!={t['slot'] for t in tasks} or any(t['prompt']!=by_slot[t['slot']]['prompt'] for t in tasks):
        raise ValueError('The generation and grading panels differ')
    executor=Path(config['executor'])
    if sha256(executor)!=config['executor_sha256']:
        raise ValueError('Unregistered native executor')
    tools=read(executor);node=Path(tools['function_node_path'])
    if sha256(node)!=tools['function_node_sha256'] or sha256(Path(config['jest_archive']))!=config['jest_sha256']:
        raise ValueError('Unregistered JavaScript runtime')
    cache=Path(config['native_cache']);modules=cache/'jest/node_modules'
    if read(modules/'jest/package.json')['version']!='30.2.0':
        raise ValueError('Use the admitted Jest version')
    plain=Sandbox(node,virtual_memory_gib=3,process_limit=1024)
    js=Sandbox(node,virtual_memory_gib=3,process_limit=1024,readonly_mounts=[(modules,'/node_modules')],
               environment={'HOME':'/tmp','TMPDIR':'/tmp','CI':'1'})
    gpu=Path(config['run']);out=Path(config['grader_directory'])
    evidence=out/'private/native-scores'
    evidence.mkdir(mode=0o700,parents=True,exist_ok=True)
    state={'phase':'checking','records':[],'dropped':[],'started_utc':utc(),'design_sha256':config['design_sha256'],
           'model_generations':0,'optimizer_updates':0,'final_test_accesses':0,'weights_public':False}
    status=out/'status.json'
    if status.exists():
        old=read(status)
        if old['design_sha256']!=config['design_sha256']:raise ValueError('Different grader protocol')
        state['started_utc']=old['started_utc']
    atomic_json(status,state)
    order=[(m,t) for m in MODELS for t in expected_tasks(tasks,m)]
    completed=set()
    try:
        while len(completed)<len(order):
            progress=False
            for model,task in order:
                slot=task['slot']
                claim_file=claim_path(gpu,model,slot)
                if (model,slot) in completed or not claim_file.exists():continue
                claim=read(claim_file)
                response,receipt=response_from(gpu,claim['directory'],model,task,design)
                if (claim['payload_sha256']!=receipt['payload_sha256'] or claim['result_sha256']!=identity_digest(response)
                        or claim['request_id']!=receipt['request_id']):
                    raise ValueError('Native grading requires the authentic first answer')
                native=by_slot[slot];target=evidence/f'{model}-{slot:03d}.json'
                if target.is_file():
                    saved=read(target)
                    if saved['claim_sha256']!=sha256(claim_file):raise ValueError('Previously graded answer changed')
                    verdict=saved['native']
                else:
                    code=extract_code(response['text'])
                    try:
                        verdict=module.score(js if task['language']=='javascript' else plain,native,code,out,bank['assets'],cache)
                    except (ParseError,json.JSONDecodeError,UnicodeError):
                        verdict={'reason':'invalid_test_report','tests':0,'passed':0,'failed':0,'skipped':0}
                    atomic_json(target,{'claim_sha256':sha256(claim_file),'code_sha256':identity_digest(code),'native':verdict})
                outcome=inspect_outcome(verdict,native['checked_tests'])
                state['records'].append({'model':model,'slot':slot,'group':task['group'],'language':task['language'],
                    'tests':native['checked_tests'],'tests_observed':verdict['tests'],'passed_tests':verdict['passed'],
                    'skips':verdict['skipped'],'native_reason':verdict['reason'],'outcome':outcome,'all_passed':outcome=='passed',
                    'input_tokens':response['input_tokens'],'generated_tokens':response['generated_tokens'],
                    'input_tokens_sha256':response['input_tokens_sha256'],'payload_sha256':receipt['payload_sha256'],
                    'generation_seconds':response['seconds'],'native_receipt_sha256':sha256(target)})
                completed.add((model,slot));progress=True;atomic_json(status,state)
            if len(completed)==len(order):break
            gpu_status=gpu/'status.json'
            if gpu_status.exists() and read(gpu_status)['phase']=='failed' and not progress:
                raise RuntimeError('The generation worker stopped before this native receipt')
            if not progress:time.sleep(3)
        prefixes={};payloads={}
        for row in state['records']:
            slot=row['slot']
            if (prefixes.setdefault(slot,row['input_tokens_sha256'])!=row['input_tokens_sha256'] or
                    payloads.setdefault(slot,row['payload_sha256'])!=row['payload_sha256']):
                raise ValueError('The models received different prompts on a paired task')
        state.update(phase='complete',finished_utc=utc(),native_scores=len(completed),matched_tasks=design['requests']['base'])
        atomic_json(status,state)
    except BaseException as error:
        state.update(phase='failed',error_type=type(error).__name__)
        atomic_json(status,state)
        raise
