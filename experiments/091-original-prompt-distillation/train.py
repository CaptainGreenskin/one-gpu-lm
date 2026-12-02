"""Distill verified solutions into their original prompts, starting with the audited 088 adapter."""
import argparse
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path

from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import identity_digest, single_writer
from one_gpu_lm.models.adapter_bundle import FILES
from one_gpu_lm.models.release_lineage import audited_training
from one_gpu_lm.verified.continuation_training import unchanged


NAME = '091-original-prompt-distillation'
EXP = Path('experiments') / NAME
JOB = Path('private') / NAME
RUN = Path('runs/q091-original-prompt-distillation')
PREVIOUS = Path('experiments/085-verified-edit-supervision/train.py')
PARENT = Path('private/088-interface-demonstration-replay/protocol.json')
DATA, SOURCES, BUNDLE, PROTOCOL = (JOB / n for n in ('training.json','sources.json','intake.json','protocol.json'))


def workers(root, design):
    if sha256(root / PREVIOUS) != design['reused_code_sha256'][str(PREVIOUS)]:
        raise ValueError('The registered tokenizer and repository replay encoder changed')
    spec = importlib.util.spec_from_file_location('verified_program_training', root / PREVIOUS)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    worker.NAME, worker.EXP, worker.JOB, worker.RUN = NAME, EXP, JOB, RUN
    worker.DATA, worker.SOURCES, worker.BUNDLE, worker.PROTOCOL = DATA, SOURCES, BUNDLE, PROTOCOL
    return worker, worker.kernel(root, design)


def encode(root, worker, engine, plan, intake):
    rows, encoded, runtime, profile = worker.materialize(engine, root, plan, intake)
    for i, (stage, row) in enumerate(zip(intake['schedule'], rows, strict=True)):
        if stage['labels'] != 'edit':
            continue
        target = intake['sources'][stage['source']]
        good = target['target_ids']
        (observed_error,) = target['competing_ids']
        fork = next(j for j,(a,b) in enumerate(zip(good,observed_error)) if a != b)
        sample = encoded[i]
        start = sample['prefix_tokens']
        engine.check(rows[i-1]['label_mode']=='whole' and rows[i-1]['source_id']==row['source_id'] and
                     sample['ids']==encoded[i-1]['ids'] and good[:fork]==observed_error[:fork] and
                     fork==target['first_differing_token'] and sample['ids'][start+fork]==good[fork],
                     'Use the first token at which the actual erroneous answer differs from a verified solution')
        # The causal LM shifts these labels internally. The one loss sees the original prompt and the shared prefix.
        labels = [-100] * len(sample['ids'])
        labels[start+fork] = good[fork]
        encoded[i] = dict(sample, labels=labels, supervised_tokens=1)
    return rows, encoded, runtime, profile


def freeze(root, worker, engine, design):
    c = engine
    parent = c.read(root/PARENT)
    parent_dir = Path(parent['run_directory'])
    review, integrity = parent_dir/'candidate-input-review.json',parent_dir/'integrity.json'
    past = audited_training(root/review,root/PARENT,root/parent['profile_path'],root/integrity)
    adapter = parent_dir/'private/adapter'
    c.check(sha256(root/PARENT)==design['parent_protocol_sha256'] and sha256(root/integrity)==design['parent_integrity_sha256']
            and unchanged(root,parent['frozen_files']) and parent['revision']==design['revision'] and
            all(sha256(root/adapter/name)==past.integrity['adapter_files_sha256'][name]==design['parent_adapter_sha256'][name]
                for name in FILES), 'Reopen the audited 088 starting weights')
    intake = c.read(root/BUNDLE)
    rights = intake['review']
    c.check(sha256(root/BUNDLE)==design['intake_sha256'] and identity_digest(rights)==design['review_sha256']
            and not rights['final_test_accesses'] and parent['recipe']==design['recipe'],'Use the registered intake and optimizer')
    parent_intake = PARENT.parent/'intake.json'
    old = c.read(root/parent_intake)
    used = {step['source'] for step in old['schedule']}
    for key,row in intake['sources'].items():
        p = row['provenance']
        c.check(p['repository']==row['repository'] in past.review['sources'] and p['split']=='train' and p['executed'],
                'Every occurrence needs its executed training source')
        if row['role']=='repository_action':
            c.check(key in used and row==old['sources'][key], 'Replay the exact previously executed repository action')
        else:
            c.check(p['training_allowed'] and row['repository']=='CaptainGreenskin/one-gpu-lm' and
                    p['student_prefix_sha256']==row['prefix_sha256'] and (p['teacher_condition']=='original')==
                    (p['student_prefix_sha256']==p['target_prompt_sha256']), 'Verify student and teacher prompt provenance')
    origins = dict(past.review['sources'])
    project = 'CaptainGreenskin/one-gpu-lm'
    own = dict(origins[project])
    c.check(own['license']=='MIT' and sha256(root/'LICENSE')==rights['project_notice_sha256'], 'Verify the project attribution')
    revisions = list(own['revisions'])
    for note in design['source_revisions']:
        c.check(note['notices']=={'LICENSE':rights['project_notice_sha256']}, 'Verify the added training-source notice')
        if note['revision'] not in {d['revision'] for d in revisions}:
            revisions.append(note)
    origins[project] = dict(own,revisions=revisions)
    rows,encoded,_,_ = encode(root,worker,c,parent,intake)
    modes = [r['label_mode'] for r in rows]
    counts = Counter(r['provenance']['repository'] for r in rows)
    c.check(modes==['whole','edit','retain','action']*design['updates'] and len(rows)==design['total_records']
            and counts==rights['source_counts'] and all(e['supervised_tokens']>0 for e in encoded),
            'Verify all four contributions in every registered optimizer step')
    ids_hash = identity_digest([e['ids'] for e in encoded])
    label_hash = identity_digest([e['labels'] for e in encoded])
    manifest = {'intake_review_sha256':identity_digest(rights),'source_counts':dict(counts),
                'parent_review_sha256':past.review_sha256,'source_revisions':design['source_revisions'],
                'verified_original_prompt_bank_sha256':rights['verified_original_prompt_bank_sha256']}
    seed = JOB/'verified-source-scope.json'
    with single_writer(root/JOB/'freeze.lock'):
        for name,value in ((DATA,rows),(SOURCES,manifest),(seed,dict(past.review,sources=origins))):
            c.preserve(root/name,value)
        files = (EXP/'train.py',EXP/'design.json',PREVIOUS,worker.ENGINE,worker.SPAN,PARENT,parent_intake,review,integrity,
                 *(adapter/n for n in FILES),DATA,SOURCES,BUNDLE,seed)
        plan = dict(parent,candidate=NAME,kind='original_prompt_self_distillation',run_directory=str(RUN),
                    data_path=str(DATA),sources_path=str(SOURCES),adapter_path=str(adapter),parent_review_path=str(review),
                    training_review_seed_path=str(seed),expected_records=len(rows),optimizer_updates=design['updates'],
                    epochs=design['epochs'],order_sha256=identity_digest([r['id'] for r in rows]),
                    inputs_sha256=ids_hash,labels_sha256=label_hash,
                    frozen_files={**parent['frozen_files'],**{str(n):sha256(root/n) for n in files}})
        c.preserve(root/PROTOCOL,plan)
    return {'protocol_sha256':sha256(root/PROTOCOL),'design_sha256':sha256(root/EXP/'design.json'),
            'registered_updates':plan['optimizer_updates'],'training_records':len(rows),
            'input_tokens':sum(len(e['ids']) for e in encoded),'supervised_tokens':sum(e['supervised_tokens'] for e in encoded),
            'ids_sha256':ids_hash,'labels_sha256':label_hash,
            'tokens_by_label_mode':{m:sum(e['supervised_tokens'] for r,e in zip(rows,encoded) if r['label_mode']==m) for m in set(modes)}}


def run(root, phase):
    design = json.loads((root/EXP/'design.json').read_bytes())
    worker,engine = workers(root,design)
    if phase=='freeze':
        return freeze(root,worker,engine,design)
    plan,public = (engine.read(root/p) for p in (PROTOCOL,JOB/'publication.json'))
    engine.check(unchanged(root,plan['frozen_files']) and public['protocol_sha256']==sha256(root/PROTOCOL)
                 and public['anonymous_files_verified'] and public['ci_conclusion']=='success','Use the actual public freeze')
    rows,encoded,runtime,profile = encode(root,worker,engine,plan,engine.read(root/BUNDLE))
    engine.check(rows==engine.read(root/DATA) and plan['inputs_sha256']==identity_digest([r['ids'] for r in encoded])
                 and plan['labels_sha256']==identity_digest([r['labels'] for r in encoded]),'Reproduce the entire registered token stream')
    if phase=='train':
        return engine.train(root,plan,rows,runtime,profile,encoded)
    return engine.audit(root,dict(plan,parent_review_path=plan['training_review_seed_path']),rows,profile,encoded)


if __name__=='__main__':
    os.umask(0o077)
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('freeze','train','audit'))
    cli.add_argument('--root',required=True,type=Path)
    args=cli.parse_args()
    print(json.dumps(run(args.root.resolve(),args.phase),allow_nan=False),flush=True)
