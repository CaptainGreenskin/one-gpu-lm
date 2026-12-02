"""Evaluate post-hoc edits to real training failures on original and additional unseen inputs."""
from difflib import SequenceMatcher
import gzip
import json
import os
from pathlib import Path
import runpy

from one_gpu_lm.common.agent_policy import validate_policy
from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import atomic_json,identity_digest,utc
from one_gpu_lm.common.tokenization import encode_prefix
from one_gpu_lm.evaluation.sandbox import extract_code


def token_edits(incorrect,correct,first,end):
    """Positive tokens touched by an edit, plus the first following retained token for every edit."""
    chosen=set()
    # The previous interval includes the first common token after the final change.
    last=end-1
    suffix=len(correct)-last
    matcher=SequenceMatcher(None,incorrect[first:len(incorrect)-suffix],correct[first:last],autojunk=False)
    for tag,_,_,start,stop in matcher.get_opcodes():
        if tag=='equal':
            continue
        chosen.update(range(first+start,first+stop))
        if first+stop<len(correct):
            chosen.add(first+stop)
    return sorted(chosen)


def read(path):
    return json.loads(Path(path).read_bytes())


def check(cfg):
    from aligned_study import MeasuredSandbox
    from transformers import AutoTokenizer

    spec=cfg['design']
    fx=Path(cfg['fixtures'])
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or os.environ.get('HF_HUB_OFFLINE')!='1' or sha256(fx)!=spec['fixtures_sha256']:
        raise ValueError('Use the offline CPU replay and frozen training-only fixtures')
    executor=Path(cfg['executor'])
    if sha256(executor)!=cfg['executor_sha256']:
        raise ValueError('The runtime manifest differs from the earlier measurements')
    environment=read(executor)
    node=Path(environment['function_node_path'])
    if sha256(node)!=environment['function_node_sha256']:
        raise ValueError('The JavaScript binary has changed')
    box=MeasuredSandbox(node,process_limit=1024)
    runtime=read('private/parent-runtime.json')
    tokenizer=AutoTokenizer.from_pretrained(runtime['model'],local_files_only=True,trust_remote_code=False)
    profile=Path(read('experiments/032-multifile-completion/evaluation-protocol.json')['evaluation_profile_path'])
    interval=Path(__file__).resolve().parent/'interval_071.py'
    if sha256(profile)!=spec['evaluation_profile_sha256'] or sha256(interval)!=spec['existing_interval_worker_sha256']:
        raise ValueError('Reuse the actual tokenizer profile and previously trained interval rule')
    opts=read(profile)['chat_template_kwargs']
    span=runpy.run_path(str(interval))['correction_span']
    tasks=json.loads(gzip.decompress(fx.read_bytes()))
    if [r['slot'] for r in tasks]!=spec['training_slots']:
        raise ValueError('Use every originally registered training miss')
    folder=Path(cfg['grader_directory'])
    folder.mkdir(exist_ok=True,parents=True)
    status={'phase':'checking','records':[],'dropped':[],'model_generations':0,'optimizer_updates':0,'final_test_accesses':0,
            'design_sha256':cfg['design_sha256'],'started_utc':utc()}
    atomic_json(folder/'status.json',status)
    for task in tasks:
        bad=task['answer_ids']
        if (task['use']!='training' or task['split']!='train' or len(task['cases'])!=task['legacy_cases']+24
                or task['additional_cases']!=24 or extract_code(tokenizer.decode(bad,skip_special_tokens=True))!=task['answer']
                or bad[-1]!=tokenizer.eos_token_id or identity_digest(task['answer'])!=task['actual_wrong_code_sha256']):
            raise ValueError('Use the intact naturally terminated training error')
        prefix,_=encode_prefix(tokenizer,task['payload']['messages'],opts,validate_policy()['format'])
        if identity_digest(prefix)!=task['input_tokens_sha256']:
            raise ValueError('The original student input tokens have changed')
        positive=task['edited']
        good=tokenizer.encode(positive+tokenizer.eos_token,add_special_tokens=False)
        original_ref=tokenizer.encode(task['target']+tokenizer.eos_token,add_special_tokens=False)
        if (original_ref!=task['reference_ids'] or good[-1]!=bad[-1] or set(tokenizer.all_special_ids).intersection(good[:-1])
                or tokenizer.decode(good,skip_special_tokens=True)!=positive):
            raise ValueError('Confirm the exact edited source and the original verified reference')
        counts={}
        masks={}
        for label,ids in [('reference',original_ref),('edited',good)]:
            start,end=span(ids,bad)
            positions=token_edits(bad,ids,start,end)
            if not positions or not set(positions)<=set(range(start,end)):
                raise ValueError('The localized token mask must lie within the original edit interval')
            counts[label]={'answer_tokens':len(ids),'interval_tokens':end-start,'edit_and_anchor_tokens':len(positions)}
            masks[label]=positions
        observations={}
        for label,source in [('original',task['answer']),('edited',positive),('reference',task['target'])]:
            first,again=box.replay(task,source),box.replay(task,source)
            observations[label]={'first':first,'again':again}
        reference=observations['reference']
        original=observations['original']
        if (reference['first']!=reference['again'] or any(not reference['first'][g]['passed'] for g in ('legacy','additional'))
                or original['first']!=original['again'] or original['first']['legacy']['passed_cases']!=task['original_passed']):
            raise ValueError('The new cases, original observations or verified reference did not reproduce')
        status['records'].append({'slot':task['slot'],'language':task['language'],'prefix_sha256':identity_digest(prefix),
                                  'counts':counts,'edited_ids':good,'edited_ids_sha256':identity_digest(good),
                                  'edited_hunk_positions':masks['edited'],'edited_source_sha256':identity_digest(positive),
                                  'response_sha256':task['real_response_sha256'],'observations':observations})
        atomic_json(folder/'status.json',status)
    status.update(phase='complete',finished_utc=utc())
    atomic_json(folder/'status.json',status)
