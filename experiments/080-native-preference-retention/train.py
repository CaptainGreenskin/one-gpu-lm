"""Train a single registered adapter and audit its native preferences and retention objective."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

from data import DATA, EXP, INTAKE, JOB, NAME, PROTOCOL, RUN, SOURCES, check, counts, freeze, materialize, ordered, preserve, read
from objective import forward_kl, reference_buckets
from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import atomic_json, gpu_lock_path, identity_digest, single_writer, utc
from one_gpu_lm.common.telemetry import Telemetry
from one_gpu_lm.models.adapter_bundle import FILES, verify_adapter
from one_gpu_lm.models.hf_runtime import Runtime
from one_gpu_lm.models.release_lineage import audited_training
from one_gpu_lm.models.verify import verify_model
from one_gpu_lm.training.decision_preference import EncodedDecision, action_log_probability, preference_backward
from one_gpu_lm.training.state import state_digest
from one_gpu_lm.verified.candidate_handoff import TRAINING_RECEIPTS, ordinary_files
from one_gpu_lm.verified.continuation_training import unchanged
from one_gpu_lm.verified.runtime_identity import verify as verify_environment


def references(model, rows, encoded, recipe):
    import torch
    decisions, margins, anchors = {}, {}, {}
    with torch.no_grad():
        for row in rows:
            key = row['id']
            e = encoded[key]
            if row['kind'] == 'correction':
                pair = EncodedDecision(tuple(e['ids']), tuple(e['rejected']), e['prefix'], 'standalone_function_code')
                decisions[key] = pair
                margins[key] = float(action_log_probability(model,pair.chosen,pair.prefix_tokens,'cuda')
                                     - action_log_probability(model,pair.rejected,pair.prefix_tokens,'cuda'))
                check(math.isfinite(margins[key]), 'Nonfinite starting preference margin')
            else:
                anchors[key] = reference_buckets(model,e['ids'],e['prefix'],recipe,'cuda')
    return decisions, margins, anchors


def save_adapter(out, runtime, model, profile, prompt):
    from peft import PeftModel
    model.gradient_checkpointing_disable()
    model.peft_config['default'].base_model_name_or_path = profile['model_id']
    model.peft_config['default'].revision = profile['revision']
    with TemporaryDirectory(dir=out/'private') as tmp:
        staged = Path(tmp)/'adapter'
        model.save_pretrained(staged, safe_serialization=True)
        files = ordinary_files(staged)
        verify_adapter(staged,profile,{n:files[n] for n in FILES})
        request = {'messages':prompt,'max_new_tokens':16}
        runtime.model = model.eval()
        before = runtime.generate(request)['ids']
        runtime.model = PeftModel.from_pretrained(model.unload(), staged, is_trainable=False).eval()
        after = runtime.generate(request)['ids']
        check(bool(before) and before==after, 'Saved adapter changed the training-only greedy reload probe')
        staged.rename(out/'private/adapter')
    return files,identity_digest(after)


def training_diagnostics(model, rows, encoded, decisions, margins, anchors):
    """Measure the final model on the same preference pairs and preserved prefix positions."""
    import torch
    result=[]
    with torch.no_grad():
        for i,row in enumerate(rows,1):
            key=row['id']
            entry={'training_row':i,'kind':row['kind']}
            if key in decisions:
                pair=decisions[key]
                margin=float(action_log_probability(model,pair.chosen,pair.prefix_tokens,'cuda')
                            -action_log_probability(model,pair.rejected,pair.prefix_tokens,'cuda'))
                entry.update(parent_margin=margins[key],final_margin=margin,margin_change=margin-margins[key])
                check(math.isfinite(margin),'Nonfinite post-update preference measurement')
            else:
                kl=float(forward_kl(model,encoded[key]['ids'],anchors[key],'cuda'))
                check(math.isfinite(kl) and kl>=-2e-5,'Invalid post-update anchor KL')
                entry.update(positions=len(anchors[key][0]),final_forward_kl=kl)
            result.append(entry)
    return result


def optimize(out, model, params, rows, encoded, plan, state):
    import torch
    recipe=plan['recipe']
    decisions,margins,anchors=references(model,rows,encoded,recipe)
    lookup={r['id']:r for r in rows}
    optimizer=torch.optim.AdamW(params,lr=recipe['learning_rate'],weight_decay=recipe['weight_decay'],foreach=False)
    steps,curve=[],[]
    sequence=ordered(plan['batches'])
    selection={'order_sha256':identity_digest(sequence),'records':len(sequence),
               'reference_margins':len(margins),'frozen_anchors':len(anchors),
               'bucket_positions':sum(len(a[0]) for a in anchors.values())}
    atomic_json(out/'selection.json',selection)
    start=time.monotonic()
    for step,groups in enumerate(plan['batches'],1):
        now=time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        group_values={}
        for kind in ('correction','program','repository'):
            values=[]
            for key in groups[kind]:
                tick=time.monotonic()
                e=encoded[key]
                if kind=='correction':
                    debit=preference_backward(model,decisions[key],margins[key],recipe['beta'],'cuda',scale=1/len(groups[kind]))
                else:
                    loss=forward_kl(model,e['ids'],anchors[key],'cuda')
                    check(bool(torch.isfinite(loss)),'Nonfinite retained policy KL')
                    val=float(loss.detach())
                    check(val >= -2e-5 and (step>1 or abs(val)<2e-5),'Starting retention probabilities changed')
                    (recipe['kl_weight']*loss/(2*len(groups[kind]))).backward()
                    debit={'loss':val}
                    del loss
                torch.cuda.synchronize()
                tokens, positions=counts(lookup[key],e,recipe)
                curve.append({'record':len(curve)+1,'update':step,'record_group_kind':kind,'tokens':tokens,
                              'supervised_tokens':positions,'seconds':time.monotonic()-tick,**debit})
                values.append(debit['loss'])
            group_values[kind]=sum(values)/len(values)
        norm=torch.nn.utils.clip_grad_norm_(params,recipe['max_grad_norm'],error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        steps.append({'step':step,'records':sum(len(items) for items in groups.values()),'learning_rate':recipe['learning_rate'],
                      'seconds':time.monotonic()-now,'grad_norm':float(norm),'dpo_loss':group_values['correction'],
                      'program_kl':group_values['program'],'repository_kl':group_values['repository'],
                      'objective':group_values['correction']+recipe['kl_weight']*(group_values['program']+group_values['repository'])/2})
        state.update(optimizer_steps=step,action_records_consumed=len(curve))
        for name,data in (('curve.json',curve),('updates.json',steps),('result.json',state)):
            atomic_json(out/name,data)
    state.update(training_seconds=time.monotonic()-start, input_tokens=sum(c['tokens'] for c in curve),
                 supervised_tokens=sum(c['supervised_tokens'] for c in curve),
                 all_selected_records_consumed=len(curve)==plan['expected_records']==len(sequence)
                 and len(steps)==plan['optimizer_updates'])
    del optimizer
    for param in params:
        param.grad=None
    selection['after_optimization']=training_diagnostics(model,rows,encoded,decisions,margins,anchors)
    atomic_json(out/'selection.json',selection)


def train(root, plan, rows, runtime_info, profile, encoded):
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    out=root/RUN
    with single_writer(gpu_lock_path()):
        active=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True,timeout=8)
        check(not active.strip() and not out.exists(),'Use the idle GPU and original registered run path')
        (out/'private').mkdir(mode=0o700,parents=True)
        state={'stage':'loading','complete':False,'started_epoch':time.time(),'started_utc':utc(),
               'protocol_sha256':sha256(root/PROTOCOL),'profile_sha256':sha256(root/plan['profile_path']),
               'data_sha256':sha256(root/DATA),'optimizer_steps':0,'action_records_consumed':0,'development_scores':0,
               'final_test_opened':False,'weights_public':False}
        atomic_json(out/'result.json',state)
        telemetry=Telemetry(out/'telemetry.csv',1)
        telemetry.start()
        try:
            atomic_json(out/'environment.json',verify_environment(read(root/plan['environment_path'])))
            model_path=Path(runtime_info['model'])
            atomic_json(out/'model-verification.json',verify_model(model_path,root/plan['model_manifest_path'],profile))
            torch.manual_seed(plan['recipe']['seed'])
            runtime=Runtime(model_path,profile,out)
            model=PeftModel.from_pretrained(runtime.model,root/plan['adapter_path'],is_trainable=True)
            names=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
            params=[p for _,p in names]
            nparams=sum(p.numel() for p in params)
            check(nparams==plan['expected_trainable_parameters'] and model.peft_config['default'].lora_dropout==0
                  and all('.lora_A.' in n or '.lora_B.' in n for n,_ in names),'Update the registered deterministic LoRA only')
            initial=state_digest(get_peft_model_state_dict(model))
            fixed=[(p,p.detach().reshape(-1)[:8].clone()) for p in model.parameters() if not p.requires_grad and p.numel()]
            model.enable_input_require_grads()
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            model.train()
            state.update(stage='training',trainable_parameters=nparams)
            atomic_json(out/'result.json',state)
            torch.cuda.reset_peak_memory_stats()
            optimize(out,model,params,rows,encoded,plan,state)
            state.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                         frozen_gradients_absent=all(p.grad is None for p in model.parameters() if not p.requires_grad),
                         frozen_sample_unchanged=all(torch.equal(p.detach().reshape(-1)[:8],v) for p,v in fixed),
                         adapter_changed=state_digest(get_peft_model_state_dict(model))!=initial)
            check(all(state[k] for k in ('all_selected_records_consumed','frozen_sample_unchanged','frozen_gradients_absent','adapter_changed')),
                  'Verify every update and frozen parameter samples')
            for p in params:
                p.grad=None
            files,probe=save_adapter(out,runtime,model,profile,rows[0]['messages'])
            atomic_json(out/'adapter.json',{'files':files,'final_test_opened':False,'weights_public':False})
            state.update(stage='completed',complete=True,saved_reload_greedy_ids_equal=True,reload_probe_ids_sha256=probe)
        except BaseException as exc:
            state.update(stage='failed',complete=False,error_type=type(exc).__name__)
            raise
        finally:
            state.update(telemetry=telemetry.stop(),finished_epoch=time.time(),finished_utc=utc(),
                         frozen_files_unchanged=unchanged(root,plan['frozen_files']))
            state['complete'] &= state['frozen_files_unchanged']
            atomic_json(out/'result.json',state)
    return state


def audit(root,plan,rows,profile,encoded):
    out=root/RUN
    state,curve,steps=(read(out/n) for n in ('result.json','curve.json','updates.json'))
    selection=read(out/'selection.json')
    ids=ordered(plan['batches'])
    check(selection['order_sha256']==plan['order_sha256']==identity_digest(ids)
          and state['protocol_sha256']==sha256(root/PROTOCOL)
          and state['profile_sha256']==sha256(root/plan['profile_path']) and state['data_sha256']==sha256(root/DATA)
          and state['complete'] and state['stage']=='completed' and state['development_scores']==0
          and all(state[k] for k in ('frozen_sample_unchanged','frozen_gradients_absent','adapter_changed','saved_reload_greedy_ids_equal',
                                     'all_selected_records_consumed','frozen_files_unchanged'))
          and len(curve)==state['action_records_consumed']==len(ids) and len(steps)==plan['optimizer_updates']==state['optimizer_steps'],
          'Training and reload receipts differ from the frozen schedule')
    indexed={r['id']:r for r in rows}
    post=selection['after_optimization']
    check(len(post)==len(rows) and [(v['training_row'],v['kind']) for v in post]==[(i,r['kind']) for i,r in enumerate(rows,1)],
          'Measure final margins and retention on every distinct training row')
    for row,value in zip(rows,post,strict=True):
        if row['kind']=='correction':
            check(math.isfinite(value['margin_change']) and math.isclose(value['final_margin']-value['parent_margin'],value['margin_change']),
                  'Mismatched post-update preference margin')
        else:
            check(counts(row,encoded[row['id']],plan['recipe'])[1]==value['positions'] and math.isfinite(value['final_forward_kl']),
                  'Post-update retention must use the registered token positions')
    j=0
    for k,(batch,step) in enumerate(zip(plan['batches'],steps,strict=True),1):
        sub={}
        for kind in ('correction','program','repository'):
            values=[]
            for key in batch[kind]:
                item=curve[j]
                j+=1
                check((item['record'],item['update'],item['record_group_kind'],item['tokens'],item['supervised_tokens'])
                      ==(j,k,kind,*counts(indexed[key],encoded[key],plan['recipe'])) and math.isfinite(item['loss']) and item['seconds']>=0,
                      'A measured example differs from its frozen token positions')
                values.append(item['loss'])
            sub[kind]=sum(values)/len(values)
        expected=sub['correction']+plan['recipe']['kl_weight']*(sub['program']+sub['repository'])/2
        check(step['step']==k and step['records']==sum(map(len,batch.values())) and math.isfinite(step['grad_norm'])
              and step['learning_rate']==plan['recipe']['learning_rate'] and math.isclose(step['objective'],expected,abs_tol=1e-8)
              and all(math.isclose(step[n],sub[g],abs_tol=1e-8) for n,g in (
                  ('dpo_loss','correction'),('program_kl','program'),('repository_kl','repository'))),
              'Optimizer update failed independent objective recomputation')
    files=ordinary_files(out/'private/adapter')
    check(files==read(out/'adapter.json')['files'],'Unexpected adapter inventory')
    restored=verify_adapter(out/'private/adapter',profile,{n:files[n] for n in FILES})
    check(restored['parameters']==state['trainable_parameters']==plan['expected_trainable_parameters'],'Unexpected tensor count')
    with single_writer(out/'audit.lock'):
        proof={'passed':True,'protocol_sha256':sha256(root/PROTOCOL),'adapter_files_sha256':files,'optimizer_updates':len(steps),
               'adapter_cpu_verification':restored,'receipt_sha256':{n:sha256(out/n) for n in sorted(TRAINING_RECEIPTS)},
               'audit_model_generations':0,'audit_optimizer_updates':0,'final_test_opened':False,'weights_public':False}
        preserve(out/'integrity.json',proof)
        parent=read(root/plan['parent_review_path'])
        counts_by_repo=Counter(indexed[key]['repository'] for key in ids)
        sources={**parent['sources'],**read(root/SOURCES)['extra']}
        updated={s:dict(v,used_records=v['used_records']+counts_by_repo[s]) for s,v in sources.items()}
        review=dict(parent,experiment=NAME,sources=updated,actual_training_data_sha256=sha256(root/DATA),
                    training_integrity_sha256=sha256(out/'integrity.json'),checkpoint_files_sha256=files,
                    source_manifest_sha256=sha256(root/SOURCES),recorded_release_rights_complete=False)
        preserve(out/'candidate-input-review.json',review)
        audited_training(out/'candidate-input-review.json',root/PROTOCOL,root/plan['profile_path'],out/'integrity.json')
    return {'passed':True,'optimizer_updates':len(steps)}


def run(root,phase):
    if phase=='freeze':
        return freeze(root)
    plan=read(root/PROTOCOL)
    proof=read(root/JOB/'publication.json')
    check(proof['protocol_sha256']==sha256(root/PROTOCOL) and proof['anonymous_files_verified'] and proof['ci_conclusion']=='success'
          and unchanged(root,plan['frozen_files']),'Restore registered actual training inputs')
    rows=read(root/DATA)
    runtime,profile,encoded=materialize(root,plan,rows)
    check(plan['ids_sha256']==identity_digest(encoded),'Tokenized training corpus differs')
    if phase=='train':
        return train(root,plan,rows,runtime,profile,encoded)
    return audit(root,plan,rows,profile,encoded)


if __name__=='__main__':
    os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('freeze','train','audit'))
    p.add_argument('--root',type=Path,required=True)
    a=p.parse_args()
    print(json.dumps(run(a.root.resolve(),a.phase),allow_nan=False),flush=True)
