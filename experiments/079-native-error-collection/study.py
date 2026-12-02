"""Collect one real 065 answer and repeat its native training-only checks."""
from pathlib import Path
import re
import tempfile
import time

from transformers import AutoTokenizer
import contract_study as native
from grade_multisource_teacher import cpp_candidate
from multisource_native_worker import run_js, run_python
from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import atomic_json, identity_digest, utc
from one_gpu_lm.evaluation.sandbox import extract_code
import recorded_073 as generation


def configure():
    generation.MODELS = ('065',)
    generation.key = lambda model, slot: f'error-bank-079-{model}-{slot:03d}'


def generate(config):
    configure()
    generation.run(config)


def verdict(task, code, expected_cases, boxes, out):
    if not code.strip():
        return {'outcome': 'empty', 'reason': 'empty_program'}
    language = task['language']
    sandbox = boxes[language]
    try:
        with tempfile.TemporaryDirectory(dir=out) as directory:
            folder = Path(directory)
            if language == 'cpp':
                score = cpp_candidate(sandbox, folder, task, code)
                if score['passed'] and score['assertions'] == expected_cases:
                    return {'outcome': 'pass', 'assertions': expected_cases}
                if score['reason'] == 'cpp_native_failure_or_timeout':
                    again = sandbox.execute(folder, ['/work/suite'], timeout=12)
                    if again['reason'] == 'runtime_error' and re.search(r'Assertion .+ failed\.', again.get('stderr', '')):
                        return {'outcome': 'test_failure', 'reason': 'cpp_assertion'}
                return {'outcome': 'execution_failure', 'reason': score['reason']}
            score = (run_js if language == 'javascript' else run_python)(sandbox, folder, task, code)
            if score['passed'] and score['assertions_run'] == expected_cases:
                return {'outcome': 'pass', 'assertions': expected_cases}
            count = task['native_examples'] if language == 'python' else task['test_declarations']
            if not score['passed'] and 0 < score['failed_cases'] <= count:
                return {'outcome': 'test_failure', 'reason': 'native_case_failure', 'tests': count,
                        'assertions': score['assertions_run'], 'failed_cases': score['failed_cases']}
            return {'outcome': 'coverage_mismatch', 'assertions': score['assertions_run']}
    except (ValueError, KeyError, OSError) as exc:
        message = str(exc)
        return {'outcome': 'execution_failure',
                'reason': message if re.fullmatch(r'[a-z_]{1,55}', message) else 'native_runner_error'}


def setup(config):
    configure()
    questions, bank, boxes = native.setup(config)
    if len(questions) != config['design']['requests']['065'] or any(t['extended']['split'] != 'training' for t in bank):
        raise ValueError('Use only the measured training reserve')
    return questions, bank, boxes


def controls(config):
    questions, bank, boxes = setup(config)
    out = Path(config['grader_directory'])
    state = {'phase': 'checking', 'records': [], 'dropped': [], 'model_generations': 0,
             'optimizer_updates': 0, 'final_test_accesses': 0, 'started_utc': utc()}
    atomic_json(out/'status.json', state)
    for question, entry in zip(questions, bank, strict=True):
        task, count = entry['extended'], entry['native_cases']
        good = verdict(task, task['target'], count, boxes, out)
        wrong = verdict(task, task['wrong_control'], count, boxes, out)
        if good != {'outcome': 'pass', 'assertions': count} or wrong['outcome'] == 'pass':
            raise ValueError('The native controls changed at slot ' + str(question['slot']))
        state['records'].append({'slot': question['slot'], 'language': task['language'],
                                 'assertions': count, 'wrong_control': wrong['outcome']})
        atomic_json(out/'status.json', state)
    state.update(phase='complete', finished_utc=utc())
    atomic_json(out/'status.json', state)


def grade(config):
    questions, bank, boxes = setup(config)
    out = Path(config['grader_directory'])
    private = out/'private'
    private.mkdir(mode=0o700, exist_ok=True)
    gpu = Path(config['run'])
    runtime = generation.read('private/parent-runtime.json')
    tokenizer = AutoTokenizer.from_pretrained(runtime['model'], local_files_only=True, trust_remote_code=False)
    state = {'phase': 'grading', 'records': [], 'dropped': [], 'model_generations': 0, 'optimizer_updates': 0,
             'final_test_accesses': 0, 'design_sha256': config['design_sha256'], 'started_utc': utc()}
    atomic_json(out/'status.json', state)
    for question, entry in zip(questions, bank, strict=True):
        slot = question['slot']
        task, expected_cases = entry['extended'], entry['native_cases']
        path = generation.claim_path(gpu, '065', slot)
        while not path.exists():
            status = gpu/'status.json'
            if status.exists() and generation.read(status)['phase'] in ('complete', 'failed'):
                raise RuntimeError('Missing generation receipt for registered slot')
            time.sleep(3)
        claim = generation.read(path)
        y, journal = generation.response_from(gpu, claim['directory'], '065', question, config['design'])
        if not (identity_digest(y) == claim['result_sha256'] and journal['payload_sha256'] == claim['payload_sha256']
                and y['input_tokens_sha256'] == entry['prefix_sha256']):
            raise ValueError('Different served answer or input')
        code = extract_code(y['text'])
        saved_to = private / f'{slot:03d}.json'
        if not saved_to.exists():
            tried = [verdict(task, code, expected_cases, boxes, out) for _ in range(2)]
            saved = {'claim_sha256': sha256(path), 'code_sha256': identity_digest(code), 'code': code, 'verdicts': tried}
            atomic_json(saved_to, saved)
        saved = generation.read(saved_to)
        if saved['claim_sha256'] != sha256(path) or saved['code'] != code or saved['code_sha256'] != identity_digest(code):
            raise ValueError('Cached answer differs from the actual generated program')
        first, second = saved['verdicts']
        complete = bool(y['ids'] and y['ids'][-1] == tokenizer.eos_token_id and not y['hit_generation_limit'])
        state['records'].append({'slot': slot, 'language': task['language'], 'native_cases': expected_cases,
             'outcome': first['outcome'], 'reason': first.get('reason', ''), 'replay_agrees': first == second,
             'candidate_ended_within_budget': complete, 'input_tokens': y['input_tokens'], 'output_tokens': len(y['ids']),
             'generation_seconds': y['seconds'], 'hit_output_limit': y['hit_generation_limit'],
             'private_native_sha256': sha256(saved_to), 'payload_sha256': journal['payload_sha256'],
             'response_sha256': claim['result_sha256'], 'code_sha256': saved['code_sha256']})
        atomic_json(out/'status.json', state)
    state.update(phase='complete', finished_utc=utc())
    atomic_json(out/'status.json', state)
