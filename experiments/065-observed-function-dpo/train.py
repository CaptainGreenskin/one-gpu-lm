"""Run a small preference continuation against the exact starting adapter."""

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

from one_gpu_lm.common.agent_policy import validate_policy
from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import atomic_json, gpu_lock_path, identity_digest, single_writer
from one_gpu_lm.common.telemetry import Telemetry
from one_gpu_lm.common.training_encoding import encode_training_example
from one_gpu_lm.models.adapter_bundle import FILES, verify_adapter
from one_gpu_lm.models.hf_runtime import Runtime
from one_gpu_lm.models.release_lineage import audited_training
from one_gpu_lm.models.verify import verify_model
from one_gpu_lm.training.decision_preference import EncodedDecision, action_log_probability, preference_backward
from one_gpu_lm.training.state import state_digest
from one_gpu_lm.verified.candidate_handoff import TRAINING_RECEIPTS, ordinary_files
from one_gpu_lm.verified.continuation_training import unchanged
from one_gpu_lm.verified.runtime_identity import verify as verify_environment


NAME = '065-observed-function-dpo'
EXPERIMENT = Path('experiments')/NAME
JOB = Path('private')/NAME
PARENT = Path('private/062-semantic-repair-sft/protocol.json')
RUN = Path('runs/q065-observed-function-dpo')


def read(path):
    return json.loads(path.read_bytes())


def check(valid, detail):
    if not valid:
        raise ValueError(detail)


def encode_pair(row, tokenizer, profile, cap):
    check(row['split']=='train' and len(row['messages'])==1 and row['messages'][0]['role']=='user',
          'Expected one audited training function prompt')
    encoding_profile = dict(profile, training={'dialogue_format':validate_policy()['format']})
    chosen, rejected = [encode_training_example({'messages':row['messages'],'target':row[name]},
                     tokenizer, encoding_profile) for name in ('chosen', 'rejected')]
    prefix = chosen['prefix_tokens']
    good, bad = chosen['ids'], rejected['ids']
    receipt = {'prefix_tokens':prefix, 'chosen_tokens':len(good)-prefix,'rejected_tokens':len(bad)-prefix,
               'chosen_sha256':identity_digest(good),'rejected_sha256':identity_digest(bad)}
    check(prefix==rejected['prefix_tokens'] and 0<prefix<=8192 and good[:prefix]==bad[:prefix] and good!=bad
          and receipt==row['encoding'] and all(0<len(ids)-prefix<=cap for ids in (good,bad)),
          'The pair differs from its audited native labels')
    return EncodedDecision(tuple(good),tuple(bad),prefix,'standalone_function_code')


def materialize(root, plan):
    from transformers import AutoTokenizer

    check(unchanged(root,plan['frozen_files']), 'Frozen pilot inputs changed')
    rows = read(root/plan['data_path'])
    profile = read(root/plan['profile_path'])
    runtime = read(root/plan['runtime_path'])
    tokenizer = AutoTokenizer.from_pretrained(runtime['model'],local_files_only=True,trust_remote_code=False)
    choices = [encode_pair(row,tokenizer,profile,plan['target_cap']) for row in rows]
    check(len(rows)==plan['expected_records'] and identity_digest([row['id'] for row in rows])==plan['order_sha256'],
          'The actual pair order differs from the verified input')
    return runtime,profile,rows,choices


def freeze(root):
    design_path = EXPERIMENT/'design.json'
    design, parent = read(root/design_path), read(root/PARENT)
    evidence = read(root/JOB/'freeze.json')
    data, sources = JOB/'pairs.private.json', JOB/'sources.private.json'
    check(design['pair_freeze']==evidence and sha256(root/PARENT)==design['parent']['protocol_sha256']
          and unchanged(root,parent['frozen_files'])
          and sha256(root/data)==evidence['rows_sha256'] and sha256(root/sources)==evidence['source_manifest_sha256']
          and design['optimizer_updates']==math.ceil(evidence['pairs']/design['recipe']['pairs_per_update'])
          and design['recipe']['seed']==parent['recipe']['seed'],
          'Bind the exact completed pair and checkpoint audits')
    run = Path(parent['run_directory'])
    adapter = run/'private/adapter'
    integrity_file = run/'integrity.json'
    review = run/'candidate-input-review.json'
    parent_training = audited_training(root/review, root/PARENT, root/parent['profile_path'], root/integrity_file)
    check(parent_training.lineage['integrity_sha256']==design['parent']['integrity_sha256']
          and all(sha256(root/adapter/name)==checksum==parent_training.integrity['adapter_files_sha256'][name]
                  for name,checksum in design['parent']['adapter_files_sha256'].items()),
          'The initial adapter must match the independently restored 062 checkpoint')
    names = ('runtime_path','profile_path','environment_path','model_manifest_path')
    paths = [*(parent[key] for key in names), PARENT, integrity_file, review,
             *(adapter/name for name in FILES), EXPERIMENT/'train.py',design_path,data,sources,
             'one_gpu_lm/training/decision_preference.py','one_gpu_lm/training/state.py']
    plan = {key:parent[key] for key in names}
    plan.update({
        'candidate':NAME,'kind':'observed_function_preference','schema_version':1,'run_directory':str(RUN),
        'model_id':parent['model_id'],'revision':parent['revision'],'data_path':str(data),'sources_path':str(sources),
        'parent_review_path':str(review),'adapter_path':str(adapter),'parent':design['parent'],'target_cap':512,
        'expected_records':evidence['pairs'],'expected_trainable_parameters':parent['expected_trainable_parameters'],
        'order_sha256':evidence['order_sha256'],'recipe':design['recipe'],'optimizer_updates':design['optimizer_updates'],
        'frozen_files':{**parent['frozen_files'],**{str(name):sha256(root/name) for name in paths}},
        'final_test_opened':False,'weights_public':False,
    })
    materialize(root,plan)
    target = root/JOB/'protocol.json'
    with single_writer(root/JOB/'plan.lock'):
        if not target.exists():
            atomic_json(target,plan)
        check(read(target)==plan, 'Preserve the exact training recipe')
    return {'protocol_sha256':sha256(target),'design_sha256':sha256(root/design_path),
            'pairs':len(read(root/data)), 'optimizer_updates':0,'final_test_opened':False}


def train(root, plan, protocol_sha, runtime_info, profile, rows, choices):
    import torch
    from peft import PeftModel, get_peft_model_state_dict

    out = root/RUN
    recipe = plan['recipe']
    with single_writer(gpu_lock_path()):
        idle = not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid',
                        '--format=csv,noheader,nounits'], timeout=8, text=True).strip()
        check(idle and not out.exists(), 'Use the idle device and unused registered run')
        storage = os.statvfs(root)
        adapter = root/plan['adapter_path']
        check(storage.f_bavail*storage.f_frsize > (adapter/FILES[1]).stat().st_size + 24*2**20,
              'The workstation lacks space for this private checkpoint')
        (out/'private').mkdir(mode=0o700,parents=True)
        telemetry = Telemetry(out/'telemetry.csv',1)
        state = {'stage':'loading','complete':False,'optimizer_steps':0,'action_records_consumed':0,
                 'started_epoch':time.time(),'protocol_sha256':protocol_sha,
                 'profile_sha256':sha256(root/plan['profile_path']),'data_sha256':sha256(root/plan['data_path']),
                 'development_scores':0,'final_test_opened':False,'weights_public':False}
        updates,curve = [],[]
        atomic_json(out/'result.json',state)
        telemetry.start()
        try:
            atomic_json(out/'environment.json',verify_environment(read(root/plan['environment_path'])))
            model_path = Path(runtime_info['model'])
            atomic_json(out/'model-verification.json',verify_model(model_path,root/plan['model_manifest_path'],profile))
            torch.manual_seed(recipe['seed'])
            runtime = Runtime(model_path,profile,out)
            model = PeftModel.from_pretrained(runtime.model,adapter,is_trainable=True)
            named = [(name,p) for name,p in model.named_parameters() if p.requires_grad]
            parameters = [p for _,p in named]
            count = sum(p.numel() for p in parameters)
            check(count==plan['expected_trainable_parameters'] and model.peft_config['default'].lora_dropout==0
                  and all('.lora_A.' in name or '.lora_B.' in name for name,_ in named),
                  'Train the fixed rank of deterministic LoRA only')
            start_state = state_digest(get_peft_model_state_dict(model))
            model.enable_input_require_grads()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            model.train()
            optimizer = torch.optim.AdamW(parameters,lr=recipe['learning_rate'],weight_decay=0.0,foreach=False)
            state.update(stage='training',trainable_parameters=count)
            torch.cuda.reset_peak_memory_stats()
            with torch.no_grad():
                margins = [float(action_log_probability(model,c.chosen,c.prefix_tokens,'cuda')
                                 -action_log_probability(model,c.rejected,c.prefix_tokens,'cuda')) for c in choices]
            width = recipe['pairs_per_update']
            atomic_json(out/'selection.json',{'pairs':len(rows),'pair_order_sha256':plan['order_sha256'],
                        'encoding_receipt_sha256':identity_digest([row['encoding'] for row in rows])})
            for start in range(0,len(rows),width):
                batch = choices[start:start+width]
                tick = time.monotonic()
                optimizer.zero_grad(set_to_none=True)
                for index, choice in enumerate(batch,start):
                    result = preference_backward(model,choice,margins[index],recipe['beta'],'cuda',scale=1/len(batch))
                    curve.append({'slot':index+1,'language':rows[index]['language'],
                                  'update':len(updates)+1,**result})
                norm = torch.nn.utils.clip_grad_norm_(parameters,recipe['max_grad_norm'],error_if_nonfinite=True)
                optimizer.step()
                torch.cuda.synchronize()
                updates.append({'step':len(updates)+1,'records':len(batch),'grad_norm':float(norm),
                                'learning_rate':recipe['learning_rate'],'seconds':time.monotonic()-tick})
                state.update(optimizer_steps=len(updates),action_records_consumed=len(curve))
                for name,value in (('curve.json',curve),('updates.json',updates),('result.json',state)):
                    atomic_json(out/name,value)
            state.update(all_selected_records_consumed=len(curve)==len(rows),
                         frozen_gradients_absent=all(p.grad is None for p in model.parameters() if not p.requires_grad),
                         adapter_changed=state_digest(get_peft_model_state_dict(model))!=start_state,
                         peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                         peak_reserved_bytes=torch.cuda.max_memory_reserved())
            check(all(state[key] for key in ('all_selected_records_consumed','frozen_gradients_absent','adapter_changed'))
                  and len(updates)==plan['optimizer_updates'], 'Complete every registered pair and update')
            del optimizer
            for p in parameters:
                p.grad = None
            model.gradient_checkpointing_disable()
            model.peft_config['default'].base_model_name_or_path=profile['model_id']
            model.peft_config['default'].revision=profile['revision']
            with TemporaryDirectory(prefix='.adapter-save-',dir=out/'private') as folder:
                staged = Path(folder)/'adapter'
                model.save_pretrained(staged,safe_serialization=True)
                files=ordinary_files(staged)
                verify_adapter(staged,profile,{name:files[name] for name in FILES})
                probe = {'messages':rows[0]['messages'],'max_new_tokens':16}
                runtime.model=model.eval()
                before=runtime.generate(probe)['ids']
                runtime.model=PeftModel.from_pretrained(model.unload(),staged,is_trainable=False).eval()
                after=runtime.generate(probe)['ids']
                check(bool(before) and before==after, 'The saved adapter changed the matched greedy reload probe')
                state.update(saved_reload_greedy_ids_equal=True,reload_probe_ids_sha256=identity_digest(after))
                staged.rename(out/'private/adapter')
            atomic_json(out/'adapter.json',{'files':files,'final_test_opened':False,'weights_public':False})
            state.update(stage='completed',complete=True)
        except BaseException as error:
            state.update(stage='failed',complete=False,error_type=type(error).__name__)
            raise
        finally:
            state.update(telemetry=telemetry.stop(),finished_epoch=time.time(),frozen_files_unchanged=unchanged(root,plan['frozen_files']))
            state['complete'] &= state['frozen_files_unchanged']
            atomic_json(out/'result.json',state)
    return state


def audit(root, plan, protocol_sha, profile, rows):
    out = root/RUN
    state,curve,steps = (read(out/name) for name in ('result.json','curve.json','updates.json'))
    flags = ('complete','all_selected_records_consumed','saved_reload_greedy_ids_equal',
             'frozen_files_unchanged','frozen_gradients_absent','adapter_changed')
    width = plan['recipe']['pairs_per_update']
    check(all(state[k] for k in flags) and state['stage']=='completed'
          and state['optimizer_steps']==len(steps)==plan['optimizer_updates']
          and state['action_records_consumed']==len(curve)==len(rows)
          and state['protocol_sha256']==protocol_sha and state['development_scores']==0
          and not state['weights_public'] and not state['final_test_opened']
          and [(row['slot'],row['update'],row['language']) for row in curve]==[
              (index+1,index//width+1,row['language']) for index,row in enumerate(rows)]
          and [row['step'] for row in steps]==list(range(1,len(steps)+1))
          and [row['records'] for row in steps]==[min(width,len(rows)-i) for i in range(0,len(rows),width)],
          'Audit the complete matched preference sequence')
    files = ordinary_files(out/'private/adapter')
    check(files==read(out/'adapter.json')['files'], 'The checkpoint contains different files')
    adapter=verify_adapter(out/'private/adapter',profile,{name:files[name] for name in FILES})
    check(adapter['parameters']==state['trainable_parameters']==plan['expected_trainable_parameters'],
          'Wrong number of restored adapter parameters')
    evidence={'schema_version':1,'passed':True,'protocol_sha256':protocol_sha,'adapter_files_sha256':files,
              'optimizer_updates':len(steps),'adapter_cpu_verification':adapter,
              'receipt_sha256':{name:sha256(out/name) for name in sorted(TRAINING_RECEIPTS)},
              'audit_model_generations':0,'audit_optimizer_updates':0,'final_test_opened':False,'weights_public':False}
    with single_writer(out/'audit.lock'):
        atomic_json(out/'integrity.json',evidence)
        parent=read(root/plan['parent_review_path'])
        additions=Counter(row['repository'] for row in rows)
        sources={name:dict(source,used_records=source['used_records']+additions[name])
                 for name,source in parent['sources'].items()}
        review=dict(parent,experiment=NAME,sources=sources,actual_training_data_sha256=state['data_sha256'],
                    training_integrity_sha256=sha256(out/'integrity.json'),checkpoint_files_sha256=files,
                    source_manifest_sha256=sha256(root/plan['sources_path']),recorded_release_rights_complete=False)
        atomic_json(out/'candidate-input-review.json',review)
        audited_training(out/'candidate-input-review.json',root/JOB/'protocol.json',
                         root/plan['profile_path'],out/'integrity.json')
    return evidence


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('freeze','train','audit'))
    parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args()
    root=args.root.resolve()
    if args.phase=='freeze':
        result=freeze(root)
    else:
        path=root/JOB/'protocol.json'
        plan,protocol_sha=read(path),sha256(path)
        registration=read(root/JOB/'publication.json')
        check(registration['protocol_sha256']==protocol_sha and registration['anonymous_files_verified']
              and registration['ci_conclusion']=='success', 'Use the original publicly verified registration')
        runtime,profile,rows,choices=materialize(root,plan)
        result=(train(root,plan,protocol_sha,runtime,profile,rows,choices) if args.phase=='train'
                else audit(root,plan,protocol_sha,profile,rows))
    print(json.dumps(result,allow_nan=False),flush=True)
