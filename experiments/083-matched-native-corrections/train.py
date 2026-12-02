"""Run one matched arm on the original 065 adapter using the frozen 080 optimizer."""
import argparse
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import sys

from one_gpu_lm.common.agent_policy import validate_policy
from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import identity_digest, single_writer
from one_gpu_lm.common.tokenization import encode_prefix
from one_gpu_lm.evaluation.sandbox import extract_code
from one_gpu_lm.models.adapter_bundle import FILES
from one_gpu_lm.models.release_lineage import audited_training
from one_gpu_lm.verified.continuation_training import unchanged

NAME='083-matched-native-corrections'
EXP=Path('experiments')/NAME
OLD=Path('experiments/080-native-preference-retention')
TEMPLATE=Path('private/080-native-preference-retention/protocol.json')
ARMS=('local','reference')


def layout(arm):
    if arm not in ARMS:
        raise ValueError('Unknown matched training arm')
    job=Path('private')/(NAME+'-'+arm)
    run=Path('runs')/('q083-matched-'+arm)
    name=NAME if arm=='local' else '083ref-matched-native-corrections'
    return job,run,name


def load_optimizer(root,arm):
    # A supervisor starts a fresh process for each arm and phase. Both use these exact optimizer bytes.
    sys.path.insert(0,str(root/OLD))
    import data
    from objective import schedule
    spec=importlib.util.spec_from_file_location('frozen_080_optimizer',root/OLD/'train.py')
    engine=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    job,run,name=layout(arm)
    engine.NAME,engine.JOB,engine.RUN=name,job,run
    engine.PROTOCOL,engine.DATA,engine.SOURCES=job/'protocol.json',job/'training.json',job/'sources.json'
    return data,engine,schedule


def materialize(root,plan,rows,data):
    from transformers import AutoTokenizer
    anchors=[r for r in rows if r['kind']!='correction']
    runtime,profile,encoded=data.materialize(root,plan,anchors)
    tokenizer=AutoTokenizer.from_pretrained(runtime['model'],local_files_only=True,trust_remote_code=False)
    fmt=validate_policy()['format']
    for row in rows:
        if row['kind']!='correction':
            continue
        prefix,_=encode_prefix(tokenizer,row['messages'],profile['chat_template_kwargs'],fmt)
        negative=row['response_ids']
        good=tokenizer.encode(row['target']+tokenizer.eos_token,add_special_tokens=False)
        p=row['provenance']
        data.check(identity_digest(prefix)==row['prefix_sha256'] and len(prefix)==row['prefix_tokens']<=8192
                   and identity_digest(negative)==p['response_ids_sha256']
                   and tokenizer.decode(negative,skip_special_tokens=True)==row['served_text']
                   and tokenizer.decode(good,skip_special_tokens=True)==row['target']
                   and negative[-1]==good[-1]==tokenizer.eos_token_id and negative!=good
                   and 0<len(good)<512 and 0<len(negative)<512
                   and len(prefix)+max(len(good),len(negative))<=profile['training']['max_sequence_length'],
                   'The physical continuation or shared serving prefix changed')
        if p['positive_source']=='checked_minimal_edit':
            data.check(identity_digest(good)==p['positive_ids_sha256'] and abs(len(good)-len(negative))*10<=len(negative),
                       'The minimal repair must match the audited token IDs')
        else:
            data.check(p['positive_source']=='upstream_reference' and identity_digest(extract_code(row['target']))==p['positive_code_sha256'],
                       'Use the executed upstream program inside the same model-output envelope')
        encoded[row['id']]={'ids':prefix+good,'rejected':prefix+negative,'prefix':len(prefix)}
    return runtime,profile,encoded


def freeze(root,arm,data,engine,schedule):
    job,run,candidate=layout(arm)
    design=data.read(root/EXP/'design.json')
    prior=data.read(root/TEMPLATE)
    data.check(sha256(root/TEMPLATE)==design['optimizer_template_protocol_sha256'] and unchanged(root,prior['frozen_files'])
               and unchanged(root,design['optimizer_source_sha256']), 'Restore frozen optimizer, lineage, notices and parent weights')
    adapter=Path(prior['adapter_path'])
    data.check(all(sha256(root/adapter/n)==design['parent_adapter_sha256'][n] for n in FILES),'Verify the actual 065 starting tensors')
    intake=data.read(root/job/'intake.json')
    rows,rights=intake['rows'],intake['rights']
    data.check(sha256(root/job/'intake.json')==design['intake_sha256'][arm] and rights['arm']==arm
               and rights['matched_panel']['panels_sha256']==design['pair_identity_sha256']
               and rights['base_revision']==prior['revision']==design['revision'] and rights['source_commit']==design['source_result_commit']
               and rights['final_test_accesses']==0 and not rights['weights_public'],'Verify the registered physical source matches')
    old_rows=data.read(root/prior['data_path'])
    anchors=[r for r in rows if r['kind']!='correction']
    data.check(anchors==[r for r in old_rows if r['kind']!='correction'] and identity_digest(anchors)==design['anchors_sha256']
               and len(rows)==len({r['id'] for r in rows}) and dict(Counter(r['kind'] for r in rows))==design['counts'],
               'Keep all and only the real eight pairs and the original 79 retention programs and actions')
    repairs=[r for r in rows if r['kind']=='correction']
    paired=[(r['id'],r['prefix_sha256'],identity_digest(r['response_ids']),r['provenance']['native_checks'],r['provenance']['extra_checks']) for r in repairs]
    data.check(identity_digest(paired)==design['pair_identity_sha256'] and
               all(r['provenance']['split']=='train' and r['provenance']['executed'] and r['provenance']['replays']==2
                   and r['provenance']['original_verdict']['outcome'] in ('execution_failure','test_failure') for r in repairs),
               'Bind all native and independent checks to measured, training-only completions')
    parent_review=Path(prior['parent_review_path'])
    parent_plan=Path('private/065-observed-function-dpo/protocol.json')
    parent=audited_training(root/parent_review,root/parent_plan,root/prior['profile_path'],root/parent_review.parent/'integrity.json')
    data.check(all(parent.integrity['adapter_files_sha256'][n]==design['parent_adapter_sha256'][n] for n in FILES),
               'Restore the original audited optimizer start')
    scope=data.read(root/prior['sources_path'])
    data.check(scope['extra']==rights['new_source_entries'] and sha256(root/parent_review)==scope['parent_review_sha256'],
               'Preserve the reviewed source and license manifest')
    for r in repairs:
        p=r['provenance']
        origin=scope['extra'][r['repository']]
        data.check(origin['license']=='MIT' and any(p['revision']==rev['revision'] and
                   p['root_notice_sha256'] in rev['notices'].values() for rev in origin['revisions']),
                   'The correction must have a pinned, verified training-source notice')
    manifest=dict(scope,source_counts=dict(Counter(r['repository'] for r in rows)),rights_sha256=identity_digest(rights),
                  source_commit=rights['source_commit'],pair_bank_sha256=rights['matched_panel']['pair_bank_sha256'])
    recipe=design['recipe']
    data.check(recipe==prior['recipe'],'Use precisely the 080 AdamW, DPO and frozen KL settings')
    batches=schedule(rows,recipe['pairs_per_update'])
    ids=data.ordered(batches)
    with single_writer(root/job/'plan.lock'):
        data.preserve(root/engine.DATA,rows)
        data.preserve(root/engine.SOURCES,manifest)
        keys=('model_id','revision','runtime_path','profile_path','environment_path','model_manifest_path','expected_trainable_parameters',
              'adapter_path','parent_review_path')
        plan={k:prior[k] for k in keys}
        tracked=[TEMPLATE,EXP/'design.json',EXP/'train.py',job/'runner.py',job/'intake.json',engine.DATA,engine.SOURCES]
        plan.update(candidate=candidate,arm=arm,kind='matched_native_preference_with_parent_kl',schema_version=1,
                    run_directory=str(run),data_path=str(engine.DATA),sources_path=str(engine.SOURCES),recipe=recipe,batches=batches,
                    optimizer_updates=len(batches),expected_records=len(ids),order_sha256=identity_digest(ids),
                    frozen_files={**prior['frozen_files'],**design['optimizer_source_sha256'],**{str(p):sha256(root/p) for p in tracked}},
                    final_test_opened=False,weights_public=False)
        _,_,encoded=materialize(root,plan,rows,data)
        indexed={r['id']:r for r in rows}
        sizes=[data.counts(indexed[k],encoded[k],recipe) for k in ids]
        plan['ids_sha256']=identity_digest(encoded)
        plan['labels_sha256']=identity_digest([[k,encoded[k]['prefix'],*v] for k,v in zip(ids,sizes,strict=True)])
        data.preserve(root/engine.PROTOCOL,plan)
    physical=[{'slot':i,'source_study':r['provenance']['source_study'],'source_slot':r['provenance']['source_slot'],
               'language':r['language'],'input_tokens':encoded[r['id']]['prefix'],'negative_tokens':len(r['response_ids']),
               'positive_tokens':len(encoded[r['id']]['ids'])-encoded[r['id']]['prefix']} for i,r in enumerate(repairs,1)]
    negative_identity=identity_digest([[k,encoded[k]['rejected']] for k in ids if indexed[k]['kind']=='correction'])
    return {'protocol_sha256':sha256(root/engine.PROTOCOL),'design_sha256':sha256(root/EXP/'design.json'),
            'arm':arm,'registered_updates':len(batches),'training_records':len(ids),'input_tokens':sum(x[0] for x in sizes),
            'supervised_tokens':sum(x[1] for x in sizes),'ids_sha256':plan['ids_sha256'],'labels_sha256':plan['labels_sha256'],
            'orders_sha256':plan['order_sha256'],'paired_negative_sequences_sha256':negative_identity,
            'encoded_anchors_sha256':identity_digest({r['id']:encoded[r['id']] for r in anchors}),'pair_lengths':physical}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('freeze','train','audit'))
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('--arm',required=True,choices=ARMS)
    args=parser.parse_args()
    root=args.root.resolve()
    os.umask(0o077)
    data,engine,schedule=load_optimizer(root,args.arm)
    if args.phase=='freeze':
        result=freeze(root,args.arm,data,engine,schedule)
    else:
        plan=data.read(root/engine.PROTOCOL)
        proof=data.read(root/engine.JOB/'publication.json')
        data.check(proof['protocol_sha256']==sha256(root/engine.PROTOCOL) and proof['anonymous_files_verified']
                   and proof['ci_conclusion']=='success' and unchanged(root,plan['frozen_files']),'Bind the published matched-arm plan')
        rows=data.read(root/engine.DATA)
        runtime,profile,encoded=materialize(root,plan,rows,data)
        data.check(plan['ids_sha256']==identity_digest(encoded),'Use the physically frozen training token IDs')
        result=(engine.train(root,plan,rows,runtime,profile,encoded) if args.phase=='train'
                else engine.audit(root,plan,rows,profile,encoded))
    print(json.dumps(result,allow_nan=False),flush=True)


if __name__=='__main__':
    main()
