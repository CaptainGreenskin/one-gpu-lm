"""Warm-start on verified multilingual programs, supervised edits and executed repository actions."""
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


NAME = '094-multilingual-repair-sft'
EXP, JOB, RUN = Path('experiments')/NAME, Path('private')/NAME, Path('runs/q094-multilingual-repair-sft')
ENCODER = Path('experiments/085-verified-edit-supervision/train.py')
PARENT = Path('private/091-original-prompt-distillation/protocol.json')
DATA, SOURCES, BUNDLE, PROTOCOL, SCOPE = (JOB/name for name in
    ('training.json','sources.json','intake.json','protocol.json','verified-source-scope.json'))


def workers(root, design):
    if sha256(root/ENCODER) != design['reused_code_sha256'][str(ENCODER)]:
        raise ValueError('Registered edit encoder has changed')
    spec = importlib.util.spec_from_file_location('verified_program_encoder',root/ENCODER)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    worker.NAME,worker.EXP,worker.JOB,worker.RUN = NAME,EXP,JOB,RUN
    worker.DATA,worker.SOURCES,worker.BUNDLE,worker.PROTOCOL = DATA,SOURCES,BUNDLE,PROTOCOL
    return worker,worker.kernel(root,design)


def checked_sources(intake, old, past, design):
    export = intake['verified_examples']
    if identity_digest(export) != design['training_export_content_sha256'] or export['probe_examples_in_export']:
        raise ValueError('Use only the audited training export from the collection')
    examples = {r['slot']:r for r in export['examples']}
    allowed = {r['slot'] for r in design['collection_roles'] if r['role'] in ('repair','retention')}
    if len(examples) != len(export['examples']) or set(examples) != allowed:
        raise ValueError('All three reserved families must remain outside the optimizer')
    prior_actions = {s['source'] for s in old['schedule'] if s['labels']=='action'}
    for key, row in intake['sources'].items():
        p = row['provenance']
        if row['repository'] != p['repository'] or row['repository'] not in past.review['sources'] or p['split']!='train' or not p['executed']:
            raise ValueError('A scheduled record is missing its executed, authorized training source')
        if row['role'] == 'repository_action':
            if key not in prior_actions or row != old['sources'][key]:
                raise ValueError('The retained repository action differs from the previous physical run')
            continue
        reference = examples[p['slot']]
        expected = [reference['observed_incorrect_ids']] if reference['role'] == 'repair' else []
        if (row['repository']!='CaptainGreenskin/one-gpu-lm' or not p['training_allowed'] or
                any(row[k]!=reference[k] for k in ('messages','target','target_ids','language','prefix_sha256','prefix_tokens')) or
                row.get('competing_ids',[])!=expected or p['student_response_sha256']!=reference['student_response_sha256'] or
                p['native_receipt_sha256']!=reference['native_replays_sha256'] or
                identity_digest(row['target_ids'])!=reference['target_ids_sha256']):
            raise ValueError('A program no longer matches the verified native reference or original incorrect answer')


def freeze(root, worker, engine, design):
    parent = engine.read(root/PARENT)
    previous_run = Path(parent['run_directory'])
    review, integrity = previous_run/'candidate-input-review.json',previous_run/'integrity.json'
    adapter = previous_run/'private/adapter'
    past = audited_training(root/review,root/PARENT,root/parent['profile_path'],root/integrity)
    engine.check(sha256(root/PARENT)==design['parent_protocol_sha256'] and sha256(root/integrity)==design['parent_integrity_sha256'] and
                 unchanged(root,parent['frozen_files']) and parent['revision']==design['revision'] and parent['recipe']==design['recipe'] and
                 all(sha256(root/adapter/n)==past.integrity['adapter_files_sha256'][n]==design['parent_adapter_sha256'][n] for n in FILES),
                 'Restore the original audited 091 optimizer endpoint')
    intake = engine.read(root/BUNDLE)
    rights = intake['review']
    engine.check(sha256(root/BUNDLE)==design['intake_sha256'] and identity_digest(rights)==design['review_sha256'] and
                 rights['final_test_accesses']==0, 'Use the registered training records and provenance')
    parent_intake = PARENT.parent/'intake.json'
    checked_sources(intake,engine.read(root/parent_intake),past,design)
    project = 'CaptainGreenskin/one-gpu-lm'
    origins = dict(past.review['sources'])
    inherited = origins[project]
    note = design['source_revision']
    engine.check(inherited['license']=='MIT' and sha256(root/'LICENSE')==rights['project_notice_sha256'] and
                 note['notices']=={'LICENSE':rights['project_notice_sha256']}, 'Retain the collection and inherited license notices')
    revisions = list(inherited['revisions'])
    if note['revision'] not in {item['revision'] for item in revisions}:
        revisions.append(note)
    origins[project] = dict(inherited,revisions=revisions)
    rows,encoded,_,_ = worker.materialize(engine,root,parent,intake)
    modes = [r['label_mode'] for r in rows]
    counts = Counter(r['provenance']['repository'] for r in rows)
    engine.check(modes==['whole','edit','retain','action']*design['updates'] and len(rows)==design['total_records'] and
                 counts==rights['source_counts'] and set(r['source_id'] for r in rows)==set(intake['sources']) and
                 all(e['supervised_tokens']>0 for e in encoded) and
                 all(rows[i]['source_id']==rows[i+1]['source_id'] and encoded[i]['ids']==encoded[i+1]['ids']
                     for i in range(0,len(rows),4)), 'Verify every paired target and retention exposure')
    manifest = {'source_counts':dict(counts),'parent_review_sha256':past.review_sha256,
                'collection_commit':note['revision'],'training_export_sha256':design['training_export_sha256'],
                'review_sha256':identity_digest(rights),'intake_sha256':sha256(root/BUNDLE)}
    with single_writer(root/JOB/'freeze.lock'):
        for path,value in ((DATA,rows),(SOURCES,manifest),(SCOPE,dict(past.review,sources=origins))):
            engine.preserve(root/path,value)
        files = (EXP/'train.py',EXP/'design.json',ENCODER,worker.ENGINE,worker.SPAN,PARENT,parent_intake,review,integrity,
                 *(adapter/n for n in FILES),DATA,SOURCES,BUNDLE,SCOPE)
        plan = dict(parent,candidate=NAME,kind='verified_multilingual_reference_and_token_edits',run_directory=str(RUN),
                    adapter_path=str(adapter),parent_review_path=str(review),training_review_seed_path=str(SCOPE),
                    data_path=str(DATA),sources_path=str(SOURCES),expected_records=len(rows),optimizer_updates=design['updates'],
                    epochs=design['epochs'],order_sha256=identity_digest([r['id'] for r in rows]),
                    inputs_sha256=identity_digest([e['ids'] for e in encoded]),labels_sha256=identity_digest([e['labels'] for e in encoded]),
                    frozen_files={**parent['frozen_files'],**{str(p):sha256(root/p) for p in files}})
        engine.preserve(root/PROTOCOL,plan)
    return {'protocol_sha256':sha256(root/PROTOCOL),'design_sha256':sha256(root/EXP/'design.json'),
            'registered_updates':plan['optimizer_updates'],'training_records':len(rows),
            'input_tokens':sum(len(e['ids']) for e in encoded),'supervised_tokens':sum(e['supervised_tokens'] for e in encoded),
            'ids_sha256':plan['inputs_sha256'],'labels_sha256':plan['labels_sha256'],
            'tokens_by_label_mode':{m:sum(e['supervised_tokens'] for r,e in zip(rows,encoded) if r['label_mode']==m) for m in set(modes)}}


def run(root, phase):
    design = json.loads((root/EXP/'design.json').read_bytes())
    worker,engine = workers(root,design)
    if phase=='freeze':
        return freeze(root,worker,engine,design)
    plan, public = (engine.read(root/p) for p in (PROTOCOL,JOB/'publication.json'))
    engine.check(unchanged(root,plan['frozen_files']) and public['protocol_sha256']==sha256(root/PROTOCOL) and
                 public['anonymous_files_verified'] and public['ci_conclusion']=='success', 'Reopen the registered 094 protocol')
    rows,encoded,runtime,profile = worker.materialize(engine,root,plan,engine.read(root/BUNDLE))
    engine.check(rows==engine.read(root/DATA) and plan['inputs_sha256']==identity_digest([e['ids'] for e in encoded]) and
                 plan['labels_sha256']==identity_digest([e['labels'] for e in encoded]), 'Reproduce every token and label')
    if phase=='train':
        return engine.train(root,plan,rows,runtime,profile,encoded)
    return engine.audit(root,dict(plan,parent_review_path=plan['training_review_seed_path']),rows,profile,encoded)


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('freeze','train','audit'))
    parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(run(args.root.resolve(),args.phase),allow_nan=False),flush=True)
