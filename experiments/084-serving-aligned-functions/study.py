"""Collect a program under the deployment prompt and replay it against original and new training inputs."""
from collections import Counter
import gzip
import json
import os
from pathlib import Path
from time import sleep

import recorded_073 as generation
from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import atomic_json, identity_digest, utc
from one_gpu_lm.evaluation.sandbox import Sandbox, extract_code
from one_gpu_lm.serving.receipt_client import payload_sha256
from study_report import disposition


def configure(cfg):
    models = list(cfg['design']['requests'])
    if models not in (['065'], ['base']):
        raise ValueError('Expect one registered 065 collection or a conditional base teacher')
    generation.MODELS = models
    generation.key = lambda model, slot: f'serving084-{model}-{slot:03d}'
    generation.expected_tasks = lambda tasks, model: tasks
    return models[0]


def generate(cfg):
    configure(cfg)
    generation.run(cfg)


class MeasuredSandbox(Sandbox):
    def execute(self, *args, **kwargs):
        result = super().execute(*args, **kwargs)
        if not result['ok']:
            code = result.get('returncode', 0)
            if code < 0 or 'bwrap:' in result.get('stderr', '') or 'resource temporarily unavailable' in result.get('stderr', '').lower():
                name = 'signal_or_runner_failure'
            else:
                name = result['reason']
            self.errors[name] += 1
        return result

    def replay(self, task, code):
        self.errors = Counter()
        n = task['legacy_cases']
        legacy = self.score(dict(task, cases=task['cases'][:n]), code)
        separate = self.score(dict(task, cases=task['cases'][n:]), code)
        return {'legacy': legacy, 'additional': separate, 'execution_errors': dict(self.errors)}


def resources(cfg):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or os.environ.get('HF_HUB_OFFLINE') != '1':
        raise RuntimeError('Use the offline CPU grader')
    spec = cfg['design']
    for key, path in [('fixtures_sha256', cfg['fixtures']), ('inputs_sha256', cfg['prompts'])]:
        if sha256(Path(path)) != spec[key]:
            raise ValueError('The registered training inputs changed')
    questions = json.loads(gzip.decompress(Path(cfg['prompts']).read_bytes()))
    tasks = json.loads(gzip.decompress(Path(cfg['fixtures']).read_bytes()))
    exe = Path(cfg['executor'])
    if sha256(exe) != cfg['executor_sha256']:
        raise ValueError('The native executor changed')
    env = generation.read(exe)
    node = Path(env['function_node_path'])
    if sha256(node) != env['function_node_sha256'] or len(tasks) != len(questions):
        raise ValueError('The runtime or enrolled task count changed')
    for q, task in zip(questions, tasks, strict=True):
        if (task['split'] != 'train' or task['slot'] != q['source_slot']
                or task['payload_sha256'] != payload_sha256(generation.payload(q))
                or task['legacy_cases'] + task['additional_cases'] != len(task['cases'])):
            raise ValueError('Use the original production-format request and split')
    return questions, tasks, MeasuredSandbox(node, process_limit=1024)


def grade(cfg):
    model = configure(cfg)
    questions, tasks, box = resources(cfg)
    folder, run = Path(cfg['grader_directory']), Path(cfg['run'])
    cache = folder / 'private'
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    state = {'phase': 'grading', 'started_utc': utc(), 'records': [], 'dropped': [],
             'design_sha256': cfg['design_sha256'], 'model_generations': 0, 'optimizer_updates': 0, 'final_test_accesses': 0}
    atomic_json(folder / 'status.json', state)
    for q, task in zip(questions, tasks, strict=True):
        claim_file = generation.claim_path(run, model, q['slot'])
        while not claim_file.is_file():
            status = run / 'status.json'
            if status.is_file() and generation.read(status)['phase'] in ('complete', 'failed'):
                raise ValueError('Missing generation receipt for an enrolled training input')
            sleep(3)
        claim = generation.read(claim_file)
        response, journal = generation.response_from(run, claim['directory'], model, q, cfg['design'])
        if (identity_digest(response) != claim['result_sha256']
                or claim['payload_sha256'] != journal['payload_sha256'] or journal['payload_sha256'] != task['payload_sha256']
                or response['input_tokens_sha256'] != task['input_tokens_sha256']):
            raise ValueError('Response must match the actual enrolled production input')
        code = extract_code(response['text'])
        path = cache / f'{q["slot"]:03d}.json'
        if not path.exists():
            atomic_json(path, {'claim_sha256': sha256(claim_file), 'code_sha256': identity_digest(code),
                               'replays': [box.replay(task, code), box.replay(task, code)]})
        saved = generation.read(path)
        if saved['claim_sha256'] != sha256(claim_file) or saved['code_sha256'] != identity_digest(code):
            raise ValueError('Cached execution belongs to another generated program')
        first, second = saved['replays']
        row = {'model': model, 'slot': q['slot'], 'source_slot': task['slot'], 'language': task['language'],
               'legacy_cases': first['legacy']['cases'], 'legacy_passed': first['legacy']['passed_cases'],
               'legacy_reason': first['legacy']['reason'], 'additional_cases': first['additional']['cases'],
               'additional_passed': first['additional']['passed_cases'], 'additional_reason': first['additional']['reason'],
               'execution_errors': first['execution_errors'], 'replay_agrees': first == second,
               'input_tokens': response['input_tokens'], 'output_tokens': len(response['ids']),
               'hit_limit': response['hit_generation_limit'], 'generation_seconds': response['seconds'],
               'response_sha256': identity_digest(response), 'code_sha256': saved['code_sha256'],
               'payload_sha256': journal['payload_sha256'], 'input_tokens_sha256': response['input_tokens_sha256']}
        row['outcome'] = disposition(row)
        state['records'].append(row)
        atomic_json(folder / 'status.json', state)
    state.update(phase='complete', finished_utc=utc())
    atomic_json(folder / 'status.json', state)


def private_answers(cfg):
    model = configure(cfg)
    qs, tasks, _ = resources(cfg)
    folder, run = Path(cfg['grader_directory']), Path(cfg['run'])
    rows = generation.read(folder / 'status.json')['records']
    result = []
    for q, task, row in zip(qs, tasks, rows, strict=True):
        claim_file = generation.claim_path(run, model, q['slot'])
        claim = generation.read(claim_file)
        response, journal = generation.response_from(run, claim['directory'], model, q, cfg['design'])
        native = generation.read(folder / 'private' / f'{q["slot"]:03d}.json')
        if (row['source_slot'] != task['slot'] or row['response_sha256'] != identity_digest(response)
                or claim['result_sha256'] != row['response_sha256'] or row['payload_sha256'] != journal['payload_sha256']
                or native['claim_sha256'] != sha256(claim_file) or native['code_sha256'] != row['code_sha256']):
            raise ValueError('Failed to recover the physical generation and double native replay')
        result.append({'row': row, 'claim': claim, 'response': response, 'native': native})
    return result
