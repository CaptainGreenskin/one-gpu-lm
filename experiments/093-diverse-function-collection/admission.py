"""Verify a project's private reference programs with its registered tokenizer and native execution sandbox."""
import gzip
import json
import os
from pathlib import Path

from one_gpu_lm.common.agent_policy import validate_policy
from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import atomic_json, identity_digest
from one_gpu_lm.common.tokenization import encode_prefix
from one_gpu_lm.common.training_encoding import encode_training_example
from one_gpu_lm.serving.receipt_client import payload_sha256


def read(path):
    return json.loads(Path(path).read_bytes())


def check(cfg):
    from aligned_study import MeasuredSandbox
    from transformers import AutoTokenizer

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or os.environ.get('HF_HUB_OFFLINE') != '1':
        raise RuntimeError('Reference admission uses the offline CPU runtime')
    bank = Path(cfg['fixtures'])
    if sha256(bank) != cfg['design']['fixtures_sha256']:
        raise ValueError('The private training fixtures have changed')
    executor = Path(cfg['executor'])
    if sha256(executor) != cfg['executor_sha256']:
        raise ValueError('The native executor has changed')
    environment = read(executor)
    node = Path(environment['function_node_path'])
    if sha256(node) != environment['function_node_sha256']:
        raise ValueError('The JavaScript binary has changed')
    box = MeasuredSandbox(node, process_limit=1024)
    runtime = read('private/parent-runtime.json')
    model = AutoTokenizer.from_pretrained(runtime['model'], local_files_only=True, trust_remote_code=False)
    profile_path = Path(read('experiments/032-multifile-completion/evaluation-protocol.json')['evaluation_profile_path'])
    if sha256(profile_path) != cfg['design']['evaluation_profile_sha256']:
        raise ValueError('The registered evaluation tokenizer profile has changed')
    fmt = validate_policy()['format']
    profile = dict(read(profile_path), training={'dialogue_format': fmt})
    folder = Path(cfg['grader_directory']); folder.mkdir(exist_ok=True, parents=True)
    tasks = json.loads(gzip.decompress(bank.read_bytes()))
    state = {'phase':'checking','records':[],'dropped':[],'design_sha256':cfg['design_sha256'],
             'model_generations':0,'optimizer_updates':0,'final_test_accesses':0}
    atomic_json(folder/'status.json',state)
    for task in tasks:
        msg = task['payload']['messages']
        if task['split'] != 'train' or payload_sha256(task['payload']) != task['payload_sha256']:
            raise ValueError('Expected a registered training-only prompt')
        prefix, _ = encode_prefix(model,msg,profile['chat_template_kwargs'],fmt)
        row = {'messages':msg,'target':task['target'],'record_group_kind':'standalone_function_code'}
        example = encode_training_example(row,model,profile)
        suffix = model.encode(task['target'] + model.eos_token, add_special_tokens=False)
        if (not 0 < len(suffix) <= 512 or len(prefix) > 8192 or suffix[-1] != model.eos_token_id
                or set(model.all_special_ids).intersection(suffix[:-1])
                or example['ids'] != prefix + suffix or example['labels'] != [-100]*len(prefix)+suffix
                or model.decode(suffix,skip_special_tokens=True) != task['target']):
            raise ValueError('Expected an exact bounded target on the deployed input prefix')
        if 'input_tokens_sha256' in task and task['input_tokens_sha256'] != identity_digest(prefix):
            raise ValueError('The imported prompt differs from its original tokenizer receipt')
        outcomes = {}
        for label,code in [('reference',task['target']),('mutation',task['wrong_control'])]:
            first = box.replay(task,code)
            second = box.replay(task,code)
            if first != second or first['execution_errors']:
                raise RuntimeError('The reference or mutation did not reproducibly execute')
            outcomes[label] = first
        for group,total in [('legacy',task['legacy_cases']),('additional',task['additional_cases'])]:
            good = outcomes['reference'][group]; bad = outcomes['mutation'][group]
            if good['cases'] != total or not good['passed'] or bad['cases'] != total:
                raise ValueError('Reference must pass every registered input')
            if task['origin'] == 'new' and (total != 12 or bad['passed_cases'] != 8):
                raise ValueError('Both case groups must expose the documented semantic change')
        if all(outcomes['mutation'][g]['passed'] for g in ('legacy','additional')):
            raise ValueError('The negative control must fail a measured case')
        state['records'].append({'slot':task['slot'],'language':task['language'],'input_tokens':len(prefix),
                                 'input_tokens_sha256':identity_digest(prefix),'target_tokens':len(suffix),
                                 'target_ids':suffix,'target_ids_sha256':identity_digest(suffix),'outcomes':outcomes})
        atomic_json(folder/'status.json',state)
    state['phase']='complete'
    atomic_json(folder/'status.json',state)
