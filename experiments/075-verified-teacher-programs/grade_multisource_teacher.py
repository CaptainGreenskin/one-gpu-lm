"""Grade only teachers' final programs on the original suites and recheck admissible labels."""
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from time import sleep
from xml.etree.ElementTree import ParseError

from transformers import AutoTokenizer
from one_gpu_lm.common.agent_policy import validate_policy
from one_gpu_lm.common.reasoning import separate
from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import atomic_json, identity_digest, utc
from one_gpu_lm.common.training_encoding import encode_training_example
from one_gpu_lm.evaluation.sandbox import extract_code
from multisource_teacher_collection import checked_input, keep, label, read, witnessed
from multisource_native_worker import CPP_TRACE, run_js, run_python


def cpp_candidate(sandbox,folder,task,code):
    (folder/'candidate.hpp').write_text(code)
    includes='\n'.join(re.findall(r'(?m)^#include\s*<[^>]+>',task['upstream_prefix']))
    prelude='#include "candidate.hpp"\n'+includes+'\n'
    result={}
    for traced in (False,True):
        (folder/'suite.cpp').write_text(prelude+(CPP_TRACE if traced else '')+task['suite'])
        compile_result=sandbox.execute(folder,['/usr/bin/g++','-std=c++17','-O0','suite.cpp','-o','suite'],timeout=35)
        if not compile_result['ok']:return {'passed':False,'reason':'cpp_compile_or_timeout'}
        run=sandbox.execute(folder,['/work/suite'],timeout=12)
        if not run['ok']:return {'passed':False,'reason':'cpp_native_failure_or_timeout'}
        if traced:
            n=run['stderr'].splitlines().count('NATIVE_ASSERT_EXECUTED')
            result={'passed':n==task['assertions'],'assertions':n,'reason':'native'}
    return result


def physical_check(q,code,new,old,module,sandboxes,assets,config,expected,out):
    lang=q['language'];sandbox=sandboxes[lang]
    if q['cohort']=='new_sources':
        task=new[q['key']]
        if task['language']!=lang:raise ValueError('Wrong new-source language')
        try:
            with tempfile.TemporaryDirectory(dir=out) as tmp:
                folder=Path(tmp)
                if lang=='cpp':return cpp_candidate(sandbox,folder,task,code)
                result=(run_js if lang=='javascript' else run_python)(sandbox,folder,task,code)
                n=result['assertions_run']
                return {'passed':result['passed'] and n==expected[q['key']],'assertions':n,'reason':'native'}
        except (OSError,ValueError,KeyError) as exc:
            return {'passed':False,'reason':str(exc)[:70] if isinstance(exc,ValueError) and re.fullmatch('[a-z_]+',str(exc)) else 'runner_or_module_failure'}
    from protocol import inspect_outcome
    task=old[int(q['key'])]
    if not task['training_allowed'] or task['split']!='train' or task['language']!=lang:raise ValueError('Wrong original training source')
    try:
        raw=module.score(sandbox,task,code,out,assets,Path(config['cache']))
    except (ParseError,ValueError,UnicodeError):
        return {'passed':False,'reason':'invalid_native_report'}
    outcome=inspect_outcome(raw,task['checked_tests'])
    return {'passed':outcome=='passed','reason':outcome,'assertions':raw['tests'],'passed_cases':raw['passed']}


def run(cfg):
    os.umask(0o077)
    os.nice(8)
    if os.environ['CUDA_VISIBLE_DEVICES'] or os.environ['HF_HUB_OFFLINE']!='1':
        raise RuntimeError('Scoring runs on the offline CPU')
    requests=checked_input(cfg)
    gpu=Path(cfg['run']);out=Path(cfg['grader']);out.mkdir(mode=0o700,parents=True,exist_ok=True)
    inputs=Path(cfg['new_bundle'])
    if sha256(inputs)!=cfg['new_bundle_sha256']:raise ValueError('Changed native fixtures')
    new={t['id']:t for t in json.loads(gzip.decompress(inputs.read_bytes()))['tasks']}
    old_cfg=cfg['old_native_config'];bank=Path(old_cfg['training_bundle'])
    if sha256(bank)!=old_cfg['training_bundle_sha256']:raise ValueError('Changed training-only recovery tasks')
    old_bank=json.loads(gzip.decompress(bank.read_bytes()))
    old={t['slot']:t for t in old_bank['tasks']}
    work=Path(cfg['old_code'])
    if any(sha256(work/f)!=h for f,h in cfg['old_code_hashes'].items()):raise ValueError('Changed the earlier native checkers')
    sys.path.insert(0,str(work.resolve()))
    from replay import runners
    module,sandboxes=runners(old_cfg)
    runtime=read('private/parent-runtime.json')
    tok=AutoTokenizer.from_pretrained(runtime['model'],local_files_only=True,trust_remote_code=False)
    teacher=read(cfg['profile']);special=set(tok.all_special_ids)
    student_cfg=read(cfg['student_profile'])
    if sha256(Path(cfg['student_profile']))!=cfg['student_profile_sha256']:raise ValueError('Different one-turn student tokenizer options')
    student=dict(student_cfg,training={'dialogue_format':validate_policy()['format']})
    private=out/'private';private.mkdir(mode=0o700,exist_ok=True)
    state={'phase':'checking','started_utc':utc(),'records':[],'dropped':[],'optimizer_updates':0,'final_test_accesses':0,'model_generations':0,
           'requests_sha256':cfg['requests_sha256'],'design_sha256':cfg['design_sha256']}
    atomic_json(out/'status.json',state)
    for q in requests:
        claim_file=gpu/'private/claims'/(label(q)+'.json')
        while not claim_file.is_file():
            status=gpu/'status.json'
            if status.exists() and read(status)['phase'] in ('failed','complete'):raise RuntimeError('Missing original teacher claim')
            sleep(3)
        claim=read(claim_file);answer,journal=witnessed(gpu,claim['directory'],q,cfg)
        if (identity_digest(answer)!=claim['result_sha256'] or journal['request_id']!=claim['request_id']
                or answer['separation']!=separate(tok,answer['ids'],teacher,q['payload'])):raise ValueError('Invalid action boundary or physical claim')
        sep=answer['separation']
        code=extract_code(sep['action_text']) if sep['valid'] else ''
        result={'passed':False,'reason':'empty_or_invalid_final_action'}
        if code:
            result=physical_check(q,code,new,old,module,sandboxes,old_bank['assets'],old_cfg,cfg['new_assertions'],out)
        task=new[q['key']] if q['cohort']=='new_sources' else old[int(q['key'])]
        messages=[{'role':'user','content':task['prompt']}]
        label_tokens=None;verified=False
        if result['passed']:
            enc=encode_training_example({'messages':messages,'target':code},tok,student)
            n=enc['prefix_tokens'];suffix=enc['ids'][n:];label_tokens=len(suffix)
            if (not answer['hit_generation_limit'] and answer['ids'][-1]==tok.eos_token_id and 0<n<=8192
                    and 0<label_tokens<=512 and suffix[-1]==tok.eos_token_id and not set(suffix[:-1])&special):
                replay=physical_check(q,code,new,old,module,sandboxes,old_bank['assets'],old_cfg,cfg['new_assertions'],out)
                if replay!=result:raise ValueError('A passing teacher program did not reproduce')
                verified=True
                keep(private/(label(q)+'.json'),{'messages':messages,'target':code,'cohort':q['cohort'],'key':q['key'],'mode':q['mode'],
                     'claim_sha256':sha256(claim_file),'payload_sha256':q['payload_sha256'],'labels_sha256':identity_digest(enc['labels']),
                     'student_prefix_tokens':n,'student_answer_tokens':label_tokens,'target_sha256':identity_digest(code),'native':replay})
        row={'task_index':q['task_index'],'cohort':q['cohort'],'language':q['language'],'mode':q['mode'],'input_tokens':answer['input_tokens'],
             'output_tokens':answer['generated_tokens'],'generation_seconds':answer['seconds'],'thought_tokens':sep['thought_tokens'],
             'final_action_tokens':sep['action_tokens'],'unclassified_tokens':sep['unclassified_tokens'],'valid_boundary':sep['valid'],
             'hit_generation_limit':answer['hit_generation_limit'],'native_pass':result['passed'],'reason':result['reason'],
             'fits_and_replayed':verified,'student_label_tokens':label_tokens}
        state['records'].append(row)
        atomic_json(out/'status.json',state)
    state.update(phase='complete',finished_utc=utc(),admissible=dict(Counter(r['mode'] for r in state['records'] if r['fits_and_replayed'])))
    atomic_json(out/'status.json',state)
