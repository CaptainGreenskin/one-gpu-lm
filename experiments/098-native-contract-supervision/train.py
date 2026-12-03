"""Supervise budgeted, originally served source contracts and keep executed repository actions."""
import argparse
from collections import Counter
from hashlib import sha256 as hash_bytes
import importlib.util
import json
import os
from pathlib import Path

from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import identity_digest
from one_gpu_lm.verified.continuation_training import unchanged


NAME='098-native-contract-supervision'
EXP, JOB, RUN=Path('experiments')/NAME,Path('private')/NAME,Path('runs/q098-native-contract-supervision')
SHARED=Path('experiments/094-multilingual-repair-sft/train.py')
DATA,SOURCES,BUNDLE,PROTOCOL,SCOPE=(JOB/name for name in
    ('training.json','sources.json','intake.json','protocol.json','verified-source-scope.json'))


def curriculum(modules, actions):
    """Cover all eligible errors first, then repeat four without replacing retention or action slots."""
    def order(module):
        return hash_bytes((NAME+'/v1/'+module).encode()).digest()

    repairs=sorted((m for m,r in modules.items() if r['role']=='repair'),key=order)
    retain=sorted((m for m,r in modules.items() if r['role']=='retention'),key=order)
    if not (5<=len(repairs)<=10 and len(retain)==len(actions)==10 and len(set(actions))==10):
        raise ValueError('Need five to ten measured errors, ten retained programs and ten distinct prior actions')
    languages=Counter(modules[m]['language'] for m in repairs)
    repeats=sorted(repairs,key=lambda m:(languages[modules[m]['language']],order(m)))
    repair_order=repairs+repeats[:10-len(repairs)]
    schedule=[]
    for repair,anchor,action in zip(repair_order,retain,actions,strict=True):
        for role,key in (('whole',repair),('edit',repair),('retain',anchor),('action',action)):
            schedule.append({'epoch':1,'labels':role,'source':key})
    return schedule


def checked_sources(intake, parent_intake, parent, design):
    export=intake['verified_examples']
    if (identity_digest(export)!=design['training_export_content_sha256'] or export['reserved_in_export']!=0
            or export['formal_final_accesses']!=0):
        raise ValueError('The training-only source and execution export changed')
    modules=export['modules']
    old_actions={s['source'] for s in parent_intake['schedule'] if s['labels']=='action'}
    actions=intake['action_order']
    if not set(actions)<=old_actions or intake['schedule']!=curriculum(modules,actions):
        raise ValueError('Reproduce the source selection and the full deterministic schedule')
    if set(intake['sources'])!=set(actions)|set(modules):
        raise ValueError('Every and only scheduled source must be present')
    for key in actions:
        if intake['sources'][key]!=parent_intake['sources'][key]:
            raise ValueError('A previously executed repository action changed')
    for key,proof in modules.items():
        row=intake['sources'][key]
        record,encoded=proof['record'],proof['encoding']
        p=row['provenance']
        if not record['training_only'] or (p['split'],p['training_allowed'],p['executed'])!=('train',True,True):
            raise ValueError('Only train-authorized original prompts may enter the optimizer')
        original=record['original_response']
        if (p['repository']!=row['repository'] or p['source_id']!=record['source_id']
                or row['language']!=record['language'] or p['source_revision']!=record['source_revision']
                or p['source_files']!=record['source_files'] or p['target_source']!=record['positive_source']
                or p['student_response_sha256']!=identity_digest(original)
                or p['native_receipt_sha256']!=record['positive_native_sha256']
                or not any(rev['revision']==p['source_revision'] and record['notice_sha256'] in rev['notices'].values()
                           for rev in parent.review['sources'][p['repository']]['revisions'])):
            raise ValueError('Each occurrence requires the correct archived upstream and its existing license notice')
        if (row['messages']!=record['messages'] or row['target']!=record['positive']
                or row['prefix_sha256']!=record['prefix_sha256'] or row['prefix_tokens']!=record['prefix_tokens']
                or row['target_ids']!=encoded['target_ids'] or identity_digest(row['target_ids'])!=encoded['target_ids_sha256']
                or original['input_tokens_sha256']!=row['prefix_sha256'] or original['hit_generation_limit']):
            raise ValueError('Match the executed original answer and separately encoded target on the same prefix')
        a,b=proof['original_native']['runs']
        if a!=b or identity_digest(proof['original_native'])!=record['original_native_sha256']:
            raise ValueError('Restore repeated upstream and additional-suite evidence on the original')
        passed=all(a[g]['outcome']=='pass' for g in ('upstream','extra'))
        if (proof['role']=='retention')!=passed:
            raise ValueError('Distinguish real student successes from errors')
        if passed:
            if (row['target_ids']!=original['ids'] or row['target']!=original['text']
                    or 'competing_ids' in row or record['positive_source']!='original_passing_student'):
                raise ValueError('Retain precisely the original passing code')
        else:
            witness=proof['witness']
            if (witness['module']!=record['module'] or row['competing_ids']!=[original['ids']]
                    or row['target_ids']==original['ids'] or not all(witness['target']['first'][:witness['semantic_cases']])
                    or all(witness['original']['first'][:witness['semantic_cases']])
                    or any(witness[role]['first']!=witness[role]['again'] for role in ('original','target'))):
                raise ValueError('Require a reproducible behavioral difference between the two actual programs')


def run(root, phase):
    design=json.loads((root/EXP/'design.json').read_bytes())
    if sha256(root/SHARED)!=design['reused_code_sha256'][str(SHARED)]:
        raise ValueError('The shared training and warm-start implementation changed')
    spec=importlib.util.spec_from_file_location('native_contract_training',root/SHARED)
    shared=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shared)
    shared.NAME,shared.EXP,shared.JOB,shared.RUN=NAME,EXP,JOB,RUN
    shared.DATA,shared.SOURCES,shared.BUNDLE,shared.PROTOCOL,shared.SCOPE=DATA,SOURCES,BUNDLE,PROTOCOL,SCOPE
    shared.checked_sources=checked_sources
    worker,engine=shared.workers(root,design)
    if engine.PROTOCOL!=PROTOCOL:
        raise ValueError('Training and auditing must record the final registered protocol path')
    materialize=worker.materialize

    def encode(c, directory, plan, intake):
        rows,encoded,runtime,profile=materialize(c,directory,plan,intake)
        for record,sample in zip(rows,encoded,strict=True):
            key=record['source_id']
            if record['label_mode']=='action':
                continue
            bound=intake['verified_examples']['modules'][key]['encoding']
            if identity_digest(sample['ids'])!=bound['ids_sha256']:
                raise ValueError('Reproduce the tokenized production request and its entire positive continuation')
            if record['label_mode']!='edit' and identity_digest(sample['labels'])!=bound['labels_sha256']:
                raise ValueError('Reproduce the independent full-answer supervision')
        return rows,encoded,runtime,profile

    worker.materialize=encode
    if phase=='freeze':
        return shared.freeze(root,worker,engine,design)
    plan=engine.read(root/PROTOCOL)
    registered=engine.read(root/JOB/'publication.json')
    expected=registered['protocol_sha256']
    if (sha256(root/PROTOCOL)!=expected or not unchanged(root,plan['frozen_files'])
            or not registered['anonymous_files_verified'] or registered['ci_conclusion']!='success'):
        raise ValueError('Use only the registered token inputs and optimizer')
    rows,encoded,runtime,profile=encode(engine,root,plan,engine.read(root/BUNDLE))
    if (rows!=engine.read(root/DATA) or identity_digest([v['ids'] for v in encoded])!=plan['inputs_sha256']
            or identity_digest([v['labels'] for v in encoded])!=plan['labels_sha256']):
        raise ValueError('The materialized optimizer stream changed')
    if phase=='train':
        result=engine.train(root,plan,rows,runtime,profile,encoded)
        receipt=root/RUN/'result.json'
    else:
        result=engine.audit(root,dict(plan,parent_review_path=plan['training_review_seed_path']),rows,profile,encoded)
        receipt=root/RUN/'integrity.json'
    if engine.read(receipt)['protocol_sha256']!=expected:
        raise ValueError('The concrete completion receipt must match the originally registered token protocol')
    return result


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('freeze','train','audit'))
    parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(run(args.root.resolve(),args.phase),allow_nan=False),flush=True)
