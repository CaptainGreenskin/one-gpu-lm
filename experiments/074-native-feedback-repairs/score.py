"""Score both matched recovery answers and verify training pairs with original native tests."""
from collections import Counter
import gzip
import json
import os
from pathlib import Path
from time import sleep
from xml.etree.ElementTree import ParseError

from one_gpu_lm.common.agent_policy import validate_policy
from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import atomic_json, identity_digest, utc
from one_gpu_lm.common.training_encoding import encode_training_example
from one_gpu_lm.evaluation.sandbox import extract_code
from feedback import ARMS, OUTCOMES
from generate import claim_path, read, response_from as initial_response
from protocol import inspect_outcome
from repair import key, registered_runtime, response_from, save_once
from replay import runners


def verified_answer(gpu, request, parent, dest):
    claim_file=gpu/'private/claims'/(key(request)+'.json')
    claim=read(claim_file)
    answer,receipt=response_from(gpu,claim['directory'],request,parent)
    if claim['payload_sha256']!=receipt['payload_sha256'] or claim['result_sha256']!=identity_digest(answer):
        raise ValueError('Recovered the wrong generation')
    if dest is not None and dest['claim_sha256']!=sha256(claim_file):
        raise ValueError('The already graded answer has a different generation claim')
    return answer,sha256(claim_file)


def native(module, sandboxes, task, program, out, bank, config):
    try:
        result=module.score(sandboxes[task['language']],task,program,out,bank['assets'],Path(config['cache']))
    except (ParseError, ValueError, UnicodeError):
        result={'passed':0,'failed':0,'skipped':0,'tests':0,'reason':'invalid_native_report'}
    return {k:result[k] for k in OUTCOMES}


def grade(config, requests, by_slot, module, sandboxes, out, bank):
    gpu=Path(config['repair_run']);evidence=out/'private/repair-scores'
    evidence.mkdir(mode=0o700,parents=True,exist_ok=True)
    identity=identity_digest(config)
    status=out/'status.json';old=read(status) if status.exists() else {}
    if old and old['configuration_sha256']!=identity:
        raise ValueError('Resume the original repair grading and intake')
    state={'phase':'checking','started_utc':old.get('started_utc',utc()),'configuration_sha256':identity,
           'records':[],'dropped':[],'model_generations':0,'optimizer_updates':0,'final_test_accesses':0}
    atomic_json(status,state)
    answers={}
    while len(answers)<len(requests):
        progressed=False
        for q in requests:
            name=key(q);slot=q['slot'];arm=q['arm']
            if (arm,slot) in answers or not (gpu/'private/claims'/(name+'.json')).is_file():
                continue
            task=by_slot[slot];path=evidence/(name+'.json')
            prior=read(path) if path.exists() else None
            answer,claim=verified_answer(gpu,q,config['parent_design'],prior)
            code=extract_code(answer['text'])
            if prior:
                if prior['code_sha256']!=identity_digest(code):
                    raise ValueError('The graded second answer changed')
                raw=prior['native']
            else:
                raw=native(module,sandboxes,task,code,out,bank,config)
                save_once(path,{'claim_sha256':claim,'code_sha256':identity_digest(code),'native':raw})
            outcome=inspect_outcome(raw,task['checked_tests'])
            row={'arm':arm,'slot':slot,'language':task['language'],'initial_outcome':q['initial_outcome'],
                 'initial_claim_sha256':q['initial_claim_sha256'],'tests':task['checked_tests'],
                 'tests_observed':raw['tests'],'passed_tests':raw['passed'],'skipped':raw['skipped'],
                 'native_reason':raw['reason'],'outcome':outcome,'input_tokens':answer['input_tokens'],
                 'generated_tokens':answer['generated_tokens'],'generation_seconds':answer['seconds'],
                 'native_receipt_sha256':sha256(path)}
            answers[arm,slot]=(row,code)
            state['records'].append(row);atomic_json(status,state);progressed=True
        if len(answers)<len(requests) and not progressed:
            gs=gpu/'status.json'
            if gs.is_file() and read(gs)['phase']=='failed':
                raise RuntimeError('The measured recovery generation stopped before this judgment')
            sleep(5)
    return state,answers


def intake(config, by_slot, module, sandboxes, out, bank, answers, state):
    from transformers import AutoTokenizer
    root,common,runtime=registered_runtime(config)
    tokenizer=AutoTokenizer.from_pretrained(runtime['model'],local_files_only=True,trust_remote_code=False)
    profile=dict(read(root/common['evaluation_profile_path']),training={'dialogue_format':validate_policy()['format']})
    special=set(tokenizer.all_special_ids or [])
    parent_run=Path(config['parent_run'])
    capture=Path(config['capture']);selection=capture/'private/selection.json'
    if sha256(selection)!=config['selection_sha256']:
        raise ValueError('The original training-only intake changed')
    sources=read(selection)['first_answers_sha256']
    pairs=[];decisions=[]
    def encode(messages,text):
        value=encode_training_example({'messages':messages,'target':text},tokenizer,profile)
        ids=value['ids'];start=value['prefix_tokens']
        if (not 0<start<=8192 or not 0<len(ids)-start<=512 or ids[-1]!=tokenizer.eos_token_id
                or any(t in special for t in ids[start:-1])):
            return None
        return ids,start
    for slot,task in sorted(by_slot.items()):
        file=capture/'private/first-answers'/f'{slot:03d}.json'
        if sha256(file)!=sources[str(slot)] or task['split']!='train' or not task['training_allowed']:
            raise ValueError('Only use original, audited training failures')
        first=read(file)
        item={'slot':slot,'language':task['language'],'first_outcome':first['outcome'],
              'repair_enrolled':('review',slot) in answers,'decision':first['disposition']}
        decisions.append(item)
        if not first['eligible']:
            continue
        if first['draft_sha256']!=identity_digest(first['draft']) or first['generated_tokens']>=512:
            raise ValueError('An incomplete or different first draft entered training intake')
        claim_file=claim_path(parent_run,'065',slot)
        claim=read(claim_file)
        original,_=initial_response(parent_run,claim['directory'],'065',task,config['parent_design'])
        if (sha256(claim_file)!=first['claim_sha256'] or claim['result_sha256']!=identity_digest(original)
                or original['hit_generation_limit'] or extract_code(original['text'])!=first['draft']):
            raise ValueError('The rejected answer differs from the actual parent generation')
        messages=[{'role':'user','content':task['prompt']}]
        negative=encode(messages,first['draft'])
        if negative is None:
            item['decision']='negative_encoding_limit'
            continue
        bad,prefix=negative
        if len(bad[:prefix])!=original['input_tokens'] or identity_digest(bad[:prefix])!=original['input_tokens_sha256']:
            raise ValueError('The training question differs from the original first-turn token prefix')
        observed=native(module,sandboxes,task,first['draft'],out,bank,config)
        if observed!=first['replay']:
            item['decision']='negative_replay_changed'
            continue
        choices=[]
        for arm in ('feedback','review'):
            if (arm,slot) in answers:
                scored,code=answers[arm,slot]
                if scored['outcome']=='passed' and scored['generated_tokens']<512:
                    choices.append(('verified_'+arm+'_repair',code,scored['native_receipt_sha256']))
        choices.append(('pinned_passing_reference',task['target'],task['provenance']['native_admission_sha256']))
        for origin,chosen,source_proof in choices:
            positive=encode(messages,chosen)
            if positive is None or positive[0]==bad:
                continue
            good,trained_prefix=positive
            if trained_prefix!=prefix or good[:prefix]!=bad[:prefix]:
                raise ValueError('Pair lost its identical original input')
            execution=native(module,sandboxes,task,chosen,out,bank,config)
            if inspect_outcome(execution,task['checked_tests'])!='passed':
                continue
            prov=task['provenance']
            pair={'id':task['id'],'language':task['language'],'repository':task['repository'],'split':'train',
                  'scope':'licensed_upstream_training','source_provenance':prov,'messages':messages,
                  'chosen':chosen,'rejected':first['draft'],'positive_origin':origin,'positive_evidence_sha256':source_proof,
                  'original_claim_sha256':first['claim_sha256'],'source_replay_sha256':sha256(file),
                  'native_assertions':execution['tests'],'negative_failed_assertions':observed['failed'],
                  'negative_native_verdict':observed,'encoding':{'prefix_tokens':prefix,'chosen_tokens':len(good)-prefix,
                  'rejected_tokens':len(bad)-prefix,'chosen_sha256':identity_digest(good),'rejected_sha256':identity_digest(bad)}}
            if prov['split']!='train' or not prov['training_allowed'] or not prov['executed'] or prov['repository']!=task['repository']:
                raise ValueError('Missing native upstream training attribution')
            pairs.append(pair)
            item.update(decision='paired',positive_origin=origin)
            break
        else:
            item['decision']='no_admissible_positive'
        state.update(phase='intake',intake_reviewed=len(decisions),pairs=len(pairs));atomic_json(out/'status.json',state)
    if len(decisions)!=len(by_slot) or len(pairs)!=len({identity_digest(r['messages']) for r in pairs}):
        raise ValueError('The intake must account for every training module and unique prompt')
    pairs.sort(key=lambda row:identity_digest(['074-native-dpo-order-v1',row['id']]))
    dest=out/'private/pairs.json';save_once(dest,pairs)
    audit={'phase':'native_pairs_verified','training_modules':len(decisions),'pairs':len(pairs),
           'pair_export_sha256':sha256(dest),'order_sha256':identity_digest([r['id'] for r in pairs]),
           'decisions':decisions,'positive_sources':dict(Counter(r['positive_origin'] for r in pairs)),
           'languages':dict(Counter(r['language'] for r in pairs)),'native_test_total':sum(r['native_assertions'] for r in pairs),
           'actually_failed_assertions':sum(r['negative_failed_assertions'] for r in pairs),
           'selection_sha256':config['selection_sha256'],'model_generations':0,'optimizer_updates':0,'final_test_accesses':0}
    save_once(out/'admission.json',audit)
    return audit


def run(config):
    os.umask(0o077)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise ValueError('Use the CPU for all repair grading and training intake')
    work=Path(config['preparation']);native_bank=Path(config['training_bundle'])
    plan=read(work/'enrollment.json')
    if (sha256(native_bank)!=config['training_bundle_sha256'] or sha256(work/'enrollment.json')!=config['enrollment_sha256']
            or sha256(work/'requests.private.json')!=plan['requests_sha256']):
        raise ValueError('Use the same training tasks and registered treatments')
    requests=read(work/'requests.private.json');bank=json.loads(gzip.decompress(native_bank.read_bytes()))
    tasks={t['slot']:t for t in bank['tasks']}
    if any(t['split']!='train' or not t['training_allowed'] for t in tasks.values()):
        raise ValueError('Reserved prompts cannot be graded for preference intake')
    module,sandboxes=runners(config)
    out=Path(config['grade']);out.mkdir(mode=0o700,parents=True,exist_ok=True)
    try:
        state,answers=grade(config,requests,tasks,module,sandboxes,out,bank)
        if len(answers)!=len(requests) or any((a,q['slot']) not in answers for a in ARMS for q in requests):
            raise ValueError('Incomplete matched second attempts')
        audit=intake(config,tasks,module,sandboxes,out,bank,answers,state)
        state.update(phase='complete',finished_utc=utc(),graded=len(answers),pairs=audit['pairs'],
                     positive_sources=audit['positive_sources'],admission_sha256=sha256(out/'admission.json'))
        atomic_json(out/'status.json',state)
    except BaseException as exc:
        path=out/'status.json'
        state=read(path) if path.is_file() else {}
        state.update(phase='failed',error_type=type(exc).__name__)
        atomic_json(path,state)
        raise
