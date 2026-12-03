"""Generate matched programs and execute both input suites in fresh offline Python processes."""
import gzip
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import recorded_073 as generation
from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import atomic_json, identity_digest, utc
from one_gpu_lm.evaluation.sandbox import Sandbox, extract_code

MODELS = ('base', '098')
DRIVER = """import importlib, json, sys
from contextlib import redirect_stdout
from io import StringIO
sys.path.insert(0, '/work')
with open('inputs.json') as f:
    source=json.load(f)
try:
    with redirect_stdout(StringIO()):
        module=importlib.import_module('answer')
        function=getattr(module,source['name'])
except SyntaxError:
    print(json.dumps({'state':'syntax_error'}))
    raise SystemExit
except Exception as error:
    print(json.dumps({'state':'load_error','kind':type(error).__name__}))
    raise SystemExit
rows=[]
for arguments in source['arguments']:
    try:
        with redirect_stdout(StringIO()):
            value=function(*arguments)
            encoded=json.dumps(value,allow_nan=False)
        rows.append({'value':json.loads(encoded)})
    except Exception as error:
        rows.append({'exception':type(error).__name__})
print(json.dumps({'state':'scored','rows':rows},allow_nan=False))
"""


def read_zip(path):
    return json.loads(gzip.decompress(Path(path).read_bytes()))


def setup(config):
    design = config['design']
    if design['requests'] != {m:8 for m in MODELS}:
        raise ValueError('Require one physical first answer from each model on all eight tasks')
    generation.MODELS = MODELS
    generation.expected_tasks = lambda tasks, model: tasks
    generation.key = lambda model, slot: f'sequence099-{model}-{slot:02d}'


def generate(config):
    setup(config)
    generation.run(config)


def run_program(box, output, fixture, code):
    with TemporaryDirectory(dir=output) as temporary:
        work = Path(temporary)
        (work/'answer.py').write_text(code)
        (work/'run.py').write_text(DRIVER)
        (work/'inputs.json').write_text(json.dumps({
            'name':fixture['name'], 'arguments':[case['args'] for case in fixture['cases']]}))
        result = box.execute(work, ['/usr/bin/python3','-I','-B','/work/run.py'], timeout=18)
    if not result['ok']:
        return {'state':result['reason']}
    try:
        values = json.loads(result['stdout'])
    except (ValueError, TypeError):
        return {'state':'invalid_output'}
    if not isinstance(values, dict) or values.get('state') not in ('syntax_error','load_error','scored'):
        return {'state':'invalid_output'}
    if values['state']=='scored' and (not isinstance(values.get('rows'),list) or len(values['rows'])!=len(fixture['cases'])
            or any(not isinstance(row,dict) or set(row) not in ({'value'},{'exception'}) for row in values['rows'])):
        return {'state':'invalid_output'}
    return values


def compare(fixture, runs):
    present = {'discovery':0, 'separate_seed':0}
    first = runs[0]
    if first['state']=='scored':
        for case, answer, reference in zip(fixture['cases'],first['rows'],fixture['expected'],strict=True):
            if 'value' in answer and identity_digest(answer['value'])==identity_digest(reference):
                present[case['cohort']]+=1
    stable = runs[0]==runs[1]
    return {'discovery_passed':present['discovery'], 'separate_seed_passed':present['separate_seed'],
            'state':first['state'], 'stable':stable, 'all_passed':stable and present=={'discovery':32,'separate_seed':16}}


def recorded(run, model, question, design):
    path = generation.claim_path(run,model,question['slot'])
    claim = generation.read(path)
    answer, journal = generation.response_from(run,claim['directory'],model,question,design)
    if (claim['result_sha256']!=identity_digest(answer) or journal['payload_sha256']!=claim['payload_sha256']
            or claim['request_id']!=generation.request_identity(generation.key(model,question['slot']),1)):
        raise ValueError('Restore the original request journal and model response')
    return path, claim, answer


def grade(config):
    from transformers import AutoTokenizer
    from one_gpu_lm.common.agent_policy import validate_policy
    from one_gpu_lm.common.tokenization import encode_prefix

    setup(config)
    design = config['design']
    if (os.environ.get('CUDA_VISIBLE_DEVICES')!='' or os.environ.get('HF_HUB_OFFLINE')!='1'
            or any(sha256(Path(config[k]))!=design[f+'_sha256'] for k,f in [('prompts','inputs'),('fixtures','fixtures')])
            or sha256(Path(config['executor']))!=config['executor_sha256']):
        raise ValueError('Require the enrolled offline CPU executor, prompts and fixtures')
    questions, fixtures = (read_zip(config[k]) for k in ('prompts','fixtures'))
    executor = generation.read(config['executor'])
    node = Path(executor['function_node_path'])
    if sha256(node)!=executor['function_node_sha256'] or len(fixtures)!=len(questions) or len(questions)!=8:
        raise ValueError('Use the pinned runtime and full panel')
    box = Sandbox(node,virtual_memory_gib=2,process_limit=1024)
    protocol = generation.read('experiments/032-multifile-completion/evaluation-protocol.json')
    profile_path = Path(protocol['evaluation_profile_path'])
    if sha256(profile_path)!=design['evaluation_profile_sha256']:
        raise ValueError('The registered decoding profile changed')
    profile = generation.read(profile_path)
    tokenizer = AutoTokenizer.from_pretrained(generation.read('private/parent-runtime.json')['model'],local_files_only=True,trust_remote_code=False)
    run,out = Path(config['run']),Path(config['grader_directory'])
    (out/'private').mkdir(mode=0o700,exist_ok=True)
    state = {'phase':'grading','records':[],'dropped':[],'design_sha256':config['design_sha256'],
             'model_generations':0,'optimizer_updates':0,'final_test_accesses':0,'started_utc':utc()}
    atomic_json(out/'status.json',state)
    for model in MODELS:
        for q, fx in zip(questions,fixtures,strict=True):
            slot=q['slot']
            if (slot!=fx['slot'] or fx['prefix_sha256']!=q['prefix_sha256'] or identity_digest(fx['expected'])!=fx['oracle_sha256']
                    or identity_digest(fx['cases'])!=fx['cases_sha256'] or len(fx['cases'])!=48
                    or [c['cohort'] for c in fx['cases']]!=['discovery']*32+['separate_seed']*16):
                raise ValueError('The private test traces differ from the native source evidence')
            target=generation.claim_path(run,model,slot)
            while not target.exists():
                p=run/'status.json'
                if p.exists() and generation.read(p)['phase'] in ('failed','complete'):
                    raise ValueError('Missing a registered first attempt')
                time.sleep(3)
            path,claim,y=recorded(run,model,q,design)
            prefix,_=encode_prefix(tokenizer,generation.payload(q)['messages'],profile['chat_template_kwargs'],validate_policy()['format'])
            if (identity_digest(prefix)!=fx['prefix_sha256'] or y['input_tokens_sha256']!=fx['prefix_sha256']
                    or len(prefix)!=y['input_tokens'] or len(prefix)!=fx['input_tokens']):
                raise ValueError('The served request token IDs differ from the CPU registration')
            code=extract_code(y['text'])
            replay=out/'private'/f'{model}-{slot:02d}.json'
            if not replay.exists():
                runs=[run_program(box,out,fx,code) for _ in range(2)]
                atomic_json(replay,{'runs':runs,'claim_sha256':sha256(path),'code_sha256':identity_digest(code)})
            native=generation.read(replay)
            if native['claim_sha256']!=sha256(path) or native['code_sha256']!=identity_digest(code):
                raise ValueError('Replays belong to another program')
            state['records'].append(dict(compare(fx,native['runs']),model=model,slot=slot,source=fx['source'],
                input_tokens=len(prefix),output_tokens=len(y['ids']),capped=y['hit_generation_limit'],
                ended=bool(y['ids'] and y['ids'][-1]==tokenizer.eos_token_id and not y['hit_generation_limit']),
                seconds=y['seconds'],prefix_sha256=fx['prefix_sha256'],payload_sha256=claim['payload_sha256'],
                response_sha256=claim['result_sha256'],code_sha256=native['code_sha256']))
            atomic_json(out/'status.json',state)
    state.update(phase='complete',finished_utc=utc())
    atomic_json(out/'status.json',state)


def private_answers(config):
    setup(config)
    run,out=Path(config['run']),Path(config['grader_directory'])
    qs=read_zip(config['prompts'])
    records=generation.read(out/'status.json')['records']
    answers=[]
    for (model,question),row in zip(((m,q) for m in MODELS for q in qs),records,strict=True):
        slot=question['slot']
        path,claim,y=recorded(run,model,question,config['design'])
        native=generation.read(out/'private'/f'{model}-{slot:02d}.json')
        if (model!=row['model'] or slot!=row['slot'] or claim['result_sha256']!=row['response_sha256']
                or sha256(path)!=native['claim_sha256'] or native['code_sha256']!=identity_digest(extract_code(y['text']))):
            raise ValueError('Incomplete private source calibration archive')
        answers.append({'row':row,'claim':claim,'response':y,'native':native})
    return answers
