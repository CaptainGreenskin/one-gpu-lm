"""Replay actual unaided 094 answers on the extra inputs frozen for the ten training errors."""
import gzip
import json
import os
from pathlib import Path

from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import atomic_json, identity_digest, utc


def check(cfg):
    from aligned_study import MeasuredSandbox

    design = cfg['design']
    fixtures = Path(cfg['fixtures'])
    executor = Path(cfg['executor'])
    if (os.environ.get('CUDA_VISIBLE_DEVICES') != '' or os.environ.get('HF_HUB_OFFLINE') != '1'
            or sha256(fixtures) != design['fixtures_sha256'] or sha256(executor) != cfg['executor_sha256']):
        raise ValueError('Require the frozen inputs and offline CPU runtime')
    environment = json.loads(executor.read_bytes())
    node = Path(environment['function_node_path'])
    if sha256(node) != environment['function_node_sha256']:
        raise ValueError('The native JavaScript runtime changed')
    sandbox = MeasuredSandbox(node, process_limit=1024)
    tasks = json.loads(gzip.decompress(fixtures.read_bytes()))
    if [t['slot'] for t in tasks] != design['training_slots']:
        raise ValueError('Include all ten original errors in registered order')
    status = Path(cfg['grader_directory'])/'status.json'
    state = {'phase':'checking','design_sha256':cfg['design_sha256'],'records':[],
             'started_utc':utc(),'model_generations':0,'optimizer_updates':0,'official_final_accesses':0}
    atomic_json(status, state)
    for task in tasks:
        if (task['split'] != 'train' or task['use'] != 'training' or task['additional_cases'] != 24
                or len(task['cases']) != task['legacy_cases']+24
                or identity_digest(task['cases']) != task['case_identity']
                or identity_digest(task['candidate']) != task['candidate_code_sha256']):
            raise ValueError('Restore the exact source program and both training-family case groups')
        first, second = (sandbox.replay(task, task['candidate']) for _ in range(2))
        if first != second or first['execution_errors'].get('signal_or_runner_failure'):
            raise RuntimeError('The two native executions disagreed or the sandbox failed')
        if (first['legacy']['cases'] != task['legacy_cases'] or first['additional']['cases'] != 24
                or first['legacy']['passed_cases'] != task['witnessed_cases_passed']):
            raise ValueError('The original score must match the prior free-generation receipt')
        state['records'].append({'slot':task['slot'],'response_sha256':task['response_sha256'],
                                 'code_sha256':task['candidate_code_sha256'],'cases_sha256':task['case_identity'],
                                 'first':first,'second':second})
        atomic_json(status, state)
    state.update(phase='complete', finished_utc=utc())
    atomic_json(status, state)
