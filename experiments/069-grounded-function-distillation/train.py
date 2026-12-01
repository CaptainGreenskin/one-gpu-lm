"""Register and train an audited mixture of one-turn functions and repository actions."""

import argparse
from collections import Counter, deque
from hashlib import sha256 as hash_bytes
import importlib.util
import json
import os
from pathlib import Path


NAME='069-grounded-function-distillation'
EXP=Path('experiments')/NAME
JOB=Path('private')/NAME
RUN=Path('runs/q069-grounded-distillation')
ENGINE=Path('experiments/066-multilingual-function-practice/train.py')


def load(root,design):
    path=root/ENGINE
    if hash_bytes(path.read_bytes()).hexdigest()!=design['reference_trainer_sha256']:
        raise ValueError('Warm-start training engine changed')
    spec=importlib.util.spec_from_file_location('registered_function_sft_engine',path)
    engine=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    engine.NAME,engine.EXP,engine.JOB,engine.RUN=NAME,EXP,JOB,RUN
    engine.DATA,engine.SOURCES=JOB/'training.json',JOB/'sources.json'
    engine.PROTOCOL,engine.BUNDLE=JOB/'protocol.json',JOB/'intake.json'
    return engine


def schedule(functions,previous):
    def order(record):
        return hash_bytes(('one-gpu-lm/069/'+record['id']).encode()).digest()

    by_language={lang:deque(sorted((r for r in functions if r['language']==lang),key=order))
                 for lang in ('python','javascript','cpp')}
    sequence=[]
    while any(by_language.values()):
        for queue in by_language.values():
            if queue:
                sequence.append(queue.popleft())
    if not sequence or len(sequence)!=len(functions) or len(sequence)%3:
        raise ValueError('Expected complete three-function groups')
    actions=[r for r in previous if r['record_group_kind']!='standalone_function_code']
    if not all(a['provenance']['executed'] and a['provenance']['split']=='train' for a in actions):
        raise ValueError('Repository replay must have native training evidence')
    kinds=sorted({r['record_group_kind'] for r in actions})
    candidates={kind:sorted((r for r in actions if r['record_group_kind']==kind),key=order) for kind in kinds}
    rows=[]; episodes=set()
    for i in range(0,len(sequence),3):
        choices=candidates[kinds[(i//3)%len(kinds)]]
        action=next(r for r in choices if r['episode_id'] not in episodes)
        episodes.add(action['episode_id'])
        rows.extend([*sequence[i:i+3],action])
    if len(rows)!=len({r['id'] for r in rows}):
        raise ValueError('Every scheduled record must be distinct')
    return rows


def freeze(root,c,design):
    batch=c.read(root/c.BUNDLE)
    parent,replay=c.read(root/c.PARENT),c.read(root/c.REPLAY)
    c.check(c.sha256(root/c.PARENT)==design['parent_protocol_sha256'] and c.unchanged(root,parent['frozen_files'])
            and c.sha256(root/c.REPLAY)==design['replay_protocol_sha256'] and c.sha256(root/c.BUNDLE)==design['intake_sha256'],
            'Check the complete registered parent, replay and training intake')
    parent_dir=Path(parent['run_directory'])
    review_path,integrity_path=parent_dir/'candidate-input-review.json',parent_dir/'integrity.json'
    evidence=c.audited_training(root/review_path,root/c.PARENT,root/parent['profile_path'],root/integrity_path)
    adapter=parent_dir/'private/adapter'
    c.check(evidence.lineage['integrity_sha256']==design['parent_integrity_sha256'] and
            all(evidence.integrity['adapter_files_sha256'][name]==c.sha256(root/adapter/name)==v
                for name,v in design['parent_adapter_sha256'].items()),'Restore exact 065 weights')
    functions=batch['functions'];proof=batch['cpu_admission']
    raw=json.dumps(functions,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
    c.check(proof['phase']=='cpu_admitted_training_functions' and hash_bytes(raw).hexdigest()==proof['inputs_sha256']==design['function_sha256']
            and proof['verified_records']==len(functions)==design['function_count'] and proof['native_assertions']==design['assertions']
            and proof['source_review_sha256']==design['rights_sha256'] and proof['final_test_accesses']==proof['optimizer_updates']==0,
            'Check every independent native reference and the admitted training prefixes')
    c.check(batch['rights']['normalized_overlap']==0 and not batch['rights']['approved_for_weight_publication']
            and c.sha256(root/'LICENSE')==design['original_license_sha256'],'Check scope, source records and original license')
    prepared=[]
    for r,receipt in zip(functions,proof['records'],strict=True):
        v=r['provenance']
        c.check(r['id']==receipt['id'] and r['language']==receipt['language'] and len(r['cases'])==receipt['cases']>0
                and r['split']==v['split']=='train' and v['repository'] in evidence.review['sources']
                and v['training_allowed'] and v['executed'],'Match language, source permission and actual execution')
        prepared.append({'id':r['id'],'episode_id':r['id'],'record_group_kind':'standalone_function_code','language':r['language'],
                         'target_kind':r['target_kind'],'family':r['family'],'messages':[{'role':'user','content':r['prompt']}],
                         'target':r['target'],'provenance':v})
    old_data,old_schedule=Path(replay['data_path']),Path(replay['schedule_path'])
    c.check(all(c.sha256(root/p)==replay['frozen_files'][str(p)] for p in (old_data,old_schedule)),'Verify the repository action replay')
    rows=schedule(prepared,[json.loads(line) for line in (root/old_data).read_bytes().splitlines()])
    c.check(len(rows)==design['total_records'] and len(rows)//4==design['optimizer_updates'] and
            not any(c.verify_private_labels(rows,(str(root),)).values()),'Check number and privacy of scheduled records')
    sources={'inherited_065_review_sha256':c.sha256(root/review_path),'original_license_sha256':design['original_license_sha256'],
             'grounded_source_review_sha256':design['rights_sha256'],'replay_protocol_sha256':c.sha256(root/c.REPLAY),
             'source_counts':dict(Counter(r['provenance']['repository'] for r in rows)),
             'target_kinds':dict(Counter(r['target_kind'] for r in functions)),
             'function_admission':c.identity_digest(proof),'order_sha256':c.identity_digest([r['id'] for r in rows])}
    c.check(set(sources['source_counts'])<=set(evidence.review['sources']),'Only verified repositories may enter the schedule')
    with c.single_writer(root/JOB/'intake.lock'):
        c.preserve(root/c.DATA,rows); c.preserve(root/c.SOURCES,sources)
        paths=(EXP/'train.py',EXP/'training-design.json',EXP/'collection-design.json',ENGINE,c.BUNDLE,c.PARENT,c.REPLAY,
               c.DATA,c.SOURCES,old_data,old_schedule,integrity_path,review_path,*(adapter/n for n in c.FILES))
        plan={k:parent[k] for k in ('model_id','revision','runtime_path','profile_path','model_manifest_path',
                                    'environment_path','expected_trainable_parameters')}
        plan.update(candidate=NAME,kind='native_function_sft_replay',schema_version=1,run_directory=str(RUN),
                    data_path=str(c.DATA),sources_path=str(c.SOURCES),adapter_path=str(adapter),parent_review_path=str(review_path),
                    recipe=design['recipe'],expected_records=len(rows),optimizer_updates=len(rows)//4,
                    order_sha256=sources['order_sha256'],frozen_files={**parent['frozen_files'],
                        **{str(p):c.sha256(root/p) for p in paths}},final_test_opened=False,weights_public=False)
        _,_,encoded=c.materialize(root,plan,rows)
        c.preserve(root/c.PROTOCOL,plan)
    return {'protocol_sha256':c.sha256(root/c.PROTOCOL),'design_sha256':c.sha256(root/EXP/'training-design.json'),
            'training_records':len(rows),'input_tokens':sum(len(e['ids']) for e in encoded),
            'supervised_tokens':sum(e['supervised_tokens'] for e in encoded),'registered_updates':plan['optimizer_updates']}


def main(root,phase):
    design=json.loads((root/EXP/'training-design.json').read_bytes())
    engine=load(root,design)
    if phase=='freeze':
        return freeze(root,engine,design)
    plan=engine.read(root/engine.PROTOCOL)
    publication=engine.read(root/JOB/'publication.json')
    engine.check(plan['candidate']==NAME and plan['run_directory']==str(RUN) and plan['recipe']==design['recipe']
                 and engine.unchanged(root,plan['frozen_files']) and publication['protocol_sha256']==engine.sha256(root/engine.PROTOCOL)
                 and publication['anonymous_files_verified'] and publication['ci_conclusion']=='success',
                 'Require the physically registered source, training schedule and public evidence')
    rows=engine.read(root/engine.DATA)
    runtime,profile,encoded=engine.materialize(root,plan,rows)
    if phase=='train':
        return engine.train(root,plan,rows,runtime,profile,encoded)
    return engine.audit(root,plan,rows,profile,encoded)


if __name__=='__main__':
    os.umask(0o077)
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('freeze','train','audit'))
    cli.add_argument('--root',type=Path,required=True)
    args=cli.parse_args()
    print(json.dumps(main(args.root.resolve(),args.phase),allow_nan=False),flush=True)
