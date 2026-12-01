"""Replay initial training failures and bind one observed diagnostic to each draft."""
from collections import Counter
import gzip
import importlib.util
import json
import os
from pathlib import Path
from time import sleep
from xml.etree.ElementTree import ParseError

from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import atomic_json, identity_digest, utc
from one_gpu_lm.evaluation.sandbox import Sandbox, extract_code
from feedback import ELIGIBLE, OUTCOMES, ObservationRunner, select
from generate import claim_path, read, response_from
from protocol import inspect_outcome


def runners(config):
    executor=Path(config['executor'])
    if sha256(executor)!=config['executor_sha256']:
        raise ValueError('The registered native executor changed')
    tools=read(executor)
    node=Path(tools['function_node_path'])
    modules=Path(config['cache'])/'jest/node_modules'
    if (sha256(node)!=tools['function_node_sha256'] or sha256(Path(config['jest_archive']))!=config['jest_sha256']
            or read(modules/'jest/package.json')['version']!='30.2.0'):
        raise ValueError('The admitted JavaScript runtime changed')
    plain=Sandbox(node,virtual_memory_gib=3,process_limit=1024)
    js=Sandbox(node,virtual_memory_gib=3,process_limit=1024,readonly_mounts=[(modules,'/node_modules')],
               environment={'HOME':'/tmp','TMPDIR':'/tmp','CI':'1'})
    checker=Path(config['checker'])
    if sha256(checker)!=config['parent_design']['native_checker_sha256']:
        raise ValueError('Use the same registered upstream check runner')
    spec=importlib.util.spec_from_file_location('original_native_checker',checker)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module,{'javascript':js,'cpp':plain,'python':plain}


def recover(config, task, prior_path, module, sandboxes, assets, work):
    gpu=Path(config['parent_run'])
    slot=task['slot']
    claim_file=claim_path(gpu,'065',slot)
    claim=read(claim_file)
    response,receipt=response_from(gpu,claim['directory'],'065',task,config['parent_design'])
    prior=read(prior_path)
    code=extract_code(response['text'])
    if (claim['result_sha256']!=identity_digest(response) or prior['claim_sha256']!=sha256(claim_file)
            or claim['request_id']!=receipt['request_id'] or claim['payload_sha256']!=receipt['payload_sha256']
            or identity_digest(code)!=prior['code_sha256']):
        raise ValueError('The first generation and native test receipts do not agree')
    verdict=prior['native']
    outcome=inspect_outcome(verdict,task['checked_tests'])
    result={'id':task['id'],'slot':slot,'group':task['group'],'language':task['language'],'split':'train',
            'eligible':False,'outcome':outcome,'generated_tokens':response['generated_tokens'],
            'tests':task['checked_tests'],'native_passes':verdict['passed'],'claim_sha256':sha256(claim_file),
            'native_receipt_sha256':sha256(prior_path),'draft_sha256':identity_digest(code)}
    if outcome=='passed':
        result['disposition']='initial_pass'
    elif response['generated_tokens']>=512:
        result['disposition']='output_cap'
    elif outcome not in ELIGIBLE or not code or not response['generated_tokens']:
        result['disposition']='no_supported_program_failure'
    else:
        runner=ObservationRunner(sandboxes[task['language']],module)
        try:
            replay=module.score(runner,task,code,work,assets,Path(config['cache']))
        except (ParseError, ValueError, UnicodeError):
            replay={}
        if any(replay.get(k)!=verdict[k] for k in OUTCOMES):
            result['disposition']='different_replay'
        elif not runner.observation:
            result['disposition']='no_diagnostic'
        else:
            result.update(eligible=True,disposition='reproduced',observation=runner.observation,
                          observation_sha256=identity_digest(runner.observation),draft=code,
                          assistant_answer=response['text'],assistant_sha256=identity_digest(response['text']),
                          replay={k:replay[k] for k in OUTCOMES})
    return result


def run(config):
    os.umask(0o077)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise ValueError('The replay uses the CPU only')
    os.nice(8)
    archive=Path(config['training_bundle'])
    if sha256(archive)!=config['training_bundle_sha256']:
        raise ValueError('The admitted training-only cohort changed')
    bank=json.loads(gzip.decompress(archive.read_bytes()))
    tasks=bank['tasks']
    if (len(tasks)!=len({t['slot'] for t in tasks}) or len(tasks)!=config['training_modules'] or
            any(t['split']!='train' or not t['training_allowed'] or t['group'] not in ('seen','collection') for t in tasks)):
        raise ValueError('Only enrolled training modules can be replayed')
    module,sandboxes=runners(config)
    work=Path(config['directory'])
    evidence=work/'private/first-answers'
    evidence.mkdir(mode=0o700,parents=True,exist_ok=True)
    status=work/'status.json'
    identity=identity_digest(config)
    old=read(status) if status.is_file() else {}
    if old and old['configuration_sha256']!=identity:
        raise ValueError('Resume the original training-only cohort and checker')
    state={'phase':'checking','started_utc':old.get('started_utc',utc()),'configuration_sha256':identity,
           'records':[],'dropped':[],'eligible':0,'dispositions':{},'model_generations':0,'optimizer_updates':0,'final_test_accesses':0}
    atomic_json(status,state)
    done=set()
    try:
        while len(done)<len(tasks):
            progressed=False
            for task in tasks:
                slot=task['slot']
                prior=Path(config['parent_grader'])/'private/native-scores'/f'065-{slot:03d}.json'
                if slot in done or not prior.is_file():
                    continue
                dest=evidence/f'{slot:03d}.json'
                if dest.is_file():
                    row=read(dest)
                    if row['native_receipt_sha256']!=sha256(prior) or row['slot']!=slot or row['id']!=task['id']:
                        raise ValueError('A completed draft has a different source')
                else:
                    row=recover(config,task,prior,module,sandboxes,bank['assets'],work)
                    atomic_json(dest,row)
                safe={k:row[k] for k in ('slot','group','language','eligible','outcome','generated_tokens','disposition')}
                state['records'].append(safe)
                state['eligible']+=int(row['eligible'])
                state['dispositions']=dict(Counter(v['disposition'] for v in state['records']))
                atomic_json(status,state)
                done.add(slot)
                progressed=True
            if len(done)<len(tasks) and not progressed:
                status_source=Path(config['parent_grader'])/'status.json'
                if status_source.is_file() and read(status_source)['phase']=='failed':
                    raise RuntimeError('The registered source grader stopped before every training answer')
                sleep(5)
        all_rows=[read(evidence/f"{t['slot']:03d}.json") for t in tasks]
        selected=select(all_rows)
        manifest={r['slot']:sha256(evidence/f"{r['slot']:03d}.json") for r in all_rows}
        selection=work/'private/selection.json'
        atomic_json(selection,{'configuration_sha256':identity,'slots':selected,'first_answers_sha256':manifest})
        state.update(phase='complete',finished_utc=utc(),selected=len(selected),
                     selection_sha256=sha256(selection))
        atomic_json(status,state)
    except BaseException as exc:
        state.update(phase='failed',error_type=type(exc).__name__)
        atomic_json(status,state)
        raise
