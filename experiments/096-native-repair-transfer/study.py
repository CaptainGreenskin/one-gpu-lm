"""Run an unassisted program or a matched repair pair and replay each answer on two native suites."""
from pathlib import Path
import json
import gzip
import re
from tempfile import TemporaryDirectory
import time

import contract_study
import error_study_079 as original
import recorded_073 as generation
from multisource_native_worker import run_js
from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import atomic_json, identity_digest, utc
from one_gpu_lm.evaluation.sandbox import extract_code


def configure(config):
    design = config['design']
    model = design['model']
    phase = design['phase']
    if model not in design['adapter_files_sha256'] or tuple(design['requests']) != (model,) or phase not in ('baseline', 'paired'):
        raise ValueError('Expect the one registered adapter and request phase')
    generation.MODELS = (model,)
    generation.expected_tasks = lambda panel, _: panel
    generation.key = lambda model, slot: f'native096-{phase}-{model}-{slot:03d}'
    return model


def generate(config):
    configure(config)
    generation.run(config)


def panel(config):
    model = configure(config)
    questions, entries, boxes = contract_study.setup(config)
    if len(entries) != config['design']['requests'][model] or len(questions) != len(entries):
        raise ValueError('Expected the full registered panel')
    for q, entry in zip(questions, entries, strict=True):
        upstream, extra = entry['extended'], entry['extra']
        if (upstream['split'] != 'training' or upstream['id'] != extra['id']
                or upstream['target'] != extra['target'] or upstream['suite'] == extra['suite']
                or entry['upstream_checks'] < 3 or entry['extra_checks'] != 6
                or entry['arm'] != q['arm'] or entry['module'] != q['module']):
            raise ValueError('The two test sets must belong to the same source module')
    return questions, entries, boxes


def score(entry, code, boxes, folder):
    return {
        'upstream': original.verdict(entry['extended'], code, entry['upstream_checks'], boxes, folder),
        'extra': original.verdict(entry['extra'], code, entry['extra_checks'], boxes, folder),
    }


def controls(config):
    qs, entries, boxes = panel(config)
    folder = Path(config['grader_directory'])
    state = {'phase':'checking', 'records':[], 'dropped':[], 'model_generations':0, 'optimizer_updates':0, 'final_test_accesses':0}
    atomic_json(folder/'status.json', state)
    for q, entry in zip(qs, entries, strict=True):
        t = entry['extended']
        scores = {}
        for label in ('target', 'wrong_control'):
            first = score(entry, t[label], boxes, folder)
            again = score(entry, t[label], boxes, folder)
            if first != again:
                raise ValueError('Nonrepeatable reference or planted defect')
            scores[label] = first
        if scores['target'] != {'upstream': {'outcome':'pass','assertions':entry['upstream_checks']},
                                'extra': {'outcome':'pass','assertions':6}}:
            state['dropped'].append({'slot':q['slot'], 'reason':'reference_failed_additional_checks', 'scores':scores})
        elif scores['wrong_control']['upstream']['outcome'] != 'test_failure':
            state['dropped'].append({'slot':q['slot'], 'reason':'upstream_assertion_did_not_distinguish', 'scores':scores})
        else:
            state['records'].append({'slot':q['slot'], 'module':q['module'], 'language':q['language'], 'scores':scores})
        atomic_json(folder/'status.json', state)
    state.update(phase='complete', finished_utc=utc())
    atomic_json(folder/'status.json', state)


def one_failure(task, code, boxes, folder):
    """Return one observation produced by this answer. Only use the original upstream suite."""
    lang = task['language']
    box = boxes[lang]
    with TemporaryDirectory(dir=folder) as temp:
        place = Path(temp)
        if lang == 'python':
            (place/'candidate.py').write_text(code)
            (place/'suite.txt').write_text(task['suite'])
            inspector = Path(__file__).with_name('diagnose_doctest_outcomes.py').read_text()
            result = box.execute(place, ['/usr/bin/python3','-B','-I','-c',inspector], timeout=12)
            if result['ok']:
                data = json.loads(result['stdout'])
                for miss in data['mismatches']:
                    if miss['kind'] in ('exception_terminal_period_only', 'equal_number_different_display'):
                        continue
                    return {'kind':miss['kind'], 'text':'Call: '+miss['call'].strip()[:155]+'\nExpected: '+miss['expected'][:170]+'\nObserved: '+miss['actual'][:170]}
        elif lang == 'javascript':
            run_js(box, place, task, code)
            data = json.loads((place/'report.json').read_bytes())
            for suite in data['testResults']:
                for test in suite['assertionResults']:
                    if test['status'] != 'failed' or not test['failureMessages']:
                        continue
                    diagnostic = re.sub(r'\x1b\[[0-9;]*m', '', test['failureMessages'][0])
                    diagnostic = re.split(r'\n\s+at\s|\n\s*>\s*\d+\s*\|', diagnostic, maxsplit=1)[0]
                    diagnostic = re.sub(r'/[^\s:]+/[^\s:]+', '<file>', diagnostic)
                    return {'kind':'jest_assertion', 'text':test['title'][:105]+'\n'+diagnostic.strip()[:380]}
        elif lang == 'cpp':
            (place/'candidate.hpp').write_text(code)
            includes = '\n'.join(re.findall(r'(?m)^#include\s*<[^>]+>', task['upstream_prefix']))
            (place/'suite.cpp').write_text('#include "candidate.hpp"\n'+includes+'\n'+task['suite'])
            result = box.execute(place, ['/usr/bin/g++','-std=c++17','-O0','suite.cpp','-o','suite'], timeout=35)
            if result['ok']:
                run = box.execute(place, ['/work/suite'], timeout=12)
                found = re.search(r"Assertion [\x60'](.+?)' failed", run.get('stderr',''))
                if found:
                    return {'kind':'cpp_assertion', 'text':'Failed assertion: '+found.group(1)[:440]}
    return None


def grade(config):
    from transformers import AutoTokenizer
    from one_gpu_lm.common.agent_policy import validate_policy
    from one_gpu_lm.common.tokenization import encode_prefix

    model = configure(config)
    questions, entries, boxes = panel(config)
    design = config['design']
    run, out = Path(config['run']), Path(config['grader_directory'])
    cache = out/'private'
    cache.mkdir(mode=0o700, exist_ok=True)
    runtime = generation.read('private/parent-runtime.json')
    tokenizer = AutoTokenizer.from_pretrained(runtime['model'], local_files_only=True, trust_remote_code=False)
    rules = generation.read('experiments/032-multifile-completion/evaluation-protocol.json')
    profile_path = Path(rules['evaluation_profile_path'])
    if sha256(profile_path) != design['evaluation_profile_sha256']:
        raise ValueError('The deployed generation profile changed')
    profile = generation.read(profile_path)
    state = {'phase':'grading','records':[],'dropped':[],'design_sha256':config['design_sha256'],
             'model_generations':0,'optimizer_updates':0,'final_test_accesses':0,'started_utc':utc()}
    atomic_json(out/'status.json',state)
    for question, entry in zip(questions, entries, strict=True):
        slot = question['slot']
        claim_file = generation.claim_path(run, model, slot)
        while not claim_file.exists():
            status = run/'status.json'
            if status.exists() and generation.read(status)['phase'] in ('complete','failed'):
                raise ValueError('A registered request lacks its actual completion')
            time.sleep(3)
        claim = generation.read(claim_file)
        y, journal = generation.response_from(run, claim['directory'], model, question, design)
        prefix, _ = encode_prefix(tokenizer,generation.payload(question)['messages'], profile['chat_template_kwargs'],validate_policy()['format'])
        if (identity_digest(y) != claim['result_sha256'] or journal['payload_sha256'] != claim['payload_sha256']
                or identity_digest(prefix) != y['input_tokens_sha256'] or len(prefix) != y['input_tokens']):
            raise ValueError('The emitted program must match its original request')
        code = extract_code(y['text'])
        complete = bool(y['ids'] and y['ids'][-1] == tokenizer.eos_token_id and not y['hit_generation_limit'])
        receipt = cache / f'{slot:03d}.json'
        if not receipt.exists():
            runs = [score(entry, code, boxes, out) for _ in range(2)]
            diag = None
            if (design['phase']=='baseline' and not entry['extended']['reserved'] and complete and runs[0]==runs[1]
                    and runs[0]['upstream']['outcome']=='test_failure'):
                first = one_failure(entry['extended'],code,boxes,out)
                second = one_failure(entry['extended'],code,boxes,out)
                if first == second and first is not None and 0 < len(first['text']) <= 550:
                    diag = first
            atomic_json(receipt, {'code_sha256':identity_digest(code),'claim_sha256':sha256(claim_file),'runs':runs,'diagnostic':diag})
        saved = generation.read(receipt)
        if saved['claim_sha256'] != sha256(claim_file) or saved['code_sha256'] != identity_digest(code):
            raise ValueError('Restored executions differ from the original model answer')
        a,b = saved['runs']
        diag = saved['diagnostic']
        state['records'].append({'model':model,'slot':slot,'module':entry['module'],'arm':entry['arm'],'language':question['language'],
            'reserved':entry['extended']['reserved'],'ended':complete,'hit_limit':bool(y['hit_generation_limit']),
            'input_tokens':len(prefix),'input_tokens_sha256':identity_digest(prefix),'output_tokens':len(y['ids']),
            'generation_seconds':y['seconds'],'upstream':a['upstream']['outcome'],'extra':a['extra']['outcome'],
            'replay_agrees':a==b,'diagnostic_kind':diag['kind'] if diag else None,'diagnostic_sha256':identity_digest(diag) if diag else None,
            'response_sha256':identity_digest(y),'payload_sha256':journal['payload_sha256'],'code_sha256':saved['code_sha256']})
        atomic_json(out/'status.json',state)
    state.update(phase='complete',finished_utc=utc())
    atomic_json(out/'status.json',state)


def private_answers(config):
    model=configure(config)
    run, out=Path(config['run']), Path(config['grader_directory'])
    entries=json.loads(gzip.decompress(Path(config['prompts']).read_bytes()))
    result=[]
    for row, req in zip(generation.read(out/'status.json')['records'], entries, strict=True):
        slot=row['slot']
        fp=generation.claim_path(run,model,slot)
        claim=generation.read(fp)
        ans, journal=generation.response_from(run,claim['directory'],model,req,config['design'])
        detail=generation.read(out/'private'/f'{slot:03d}.json')
        if (detail['claim_sha256']!=sha256(fp) or row['response_sha256']!=claim['result_sha256'] or identity_digest(ans)!=claim['result_sha256']
                or row['payload_sha256']!=journal['payload_sha256'] or row['code_sha256']!=identity_digest(extract_code(ans['text']))):
            raise ValueError('Restored physical response mismatch')
        result.append({'row':row,'claim':claim,'response':ans,'native':detail})
    return result
