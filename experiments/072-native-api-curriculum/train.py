"""Train one verified pass over native modules and previously executed repository actions."""
import argparse
from collections import Counter
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path


NAME = '072-native-api-curriculum'
EXP = Path('experiments') / NAME
ENGINE = Path('experiments/066-multilingual-function-practice/train.py')
TEMPLATE = Path('private/070-function-epoch-sweep-1/protocol.json')
JOB = Path('private') / NAME
RUN = Path('runs/q072-native-api')


def configure(root, design):
    path = root / ENGINE
    if sha256(path.read_bytes()).hexdigest() != design['reference_trainer_sha256']:
        raise ValueError('Registered training engine differs')
    spec = importlib.util.spec_from_file_location('native_module_sft_engine', path)
    c = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c)
    c.NAME, c.EXP, c.JOB, c.RUN = NAME, EXP, JOB, RUN
    c.DATA, c.SOURCES, c.PROTOCOL, c.BUNDLE = (JOB / n for n in ('training.json','sources.json','protocol.json','intake.json'))
    return c


def materialize(c,root,plan,intake):
    from transformers import AutoTokenizer
    runtime,profile = c.read(root/plan['runtime_path']),c.read(root/plan['profile_path'])
    tokenizer=AutoTokenizer.from_pretrained(runtime['model'],local_files_only=True,trust_remote_code=False)
    native=dict(profile,training=dict(profile['training'],dialogue_format=c.validate_policy()['format']))
    encoded=[]
    for row in intake['rows']:
        is_module=row['record_group_kind']=='standalone_function_code'
        observed=c.encode_training_example(row,tokenizer,native if is_module else profile)
        proof=intake['encoding'][row['id']]
        n=observed['prefix_tokens']
        ids=observed['ids']
        c.check(c.identity_digest(observed['labels'])==proof['labels_sha256'] and
                observed['labels']==[-100]*n+ids[n:] and observed['supervised_tokens']==proof['supervised_tokens']
                and 0<n<len(ids)<=profile['training']['max_sequence_length'],'Verify the complete registered native label sequence')
        if is_module:
            c.check(n==proof['prefix_tokens'] and proof['supervised_tokens']<=512 and ids[-1]==tokenizer.eos_token_id
                    and sha256(row['target'].encode()).hexdigest()==proof['target_sha256'],
                    'Train only the complete module that passed its native test suite')
        else:
            c.check(len(ids)==proof['tokens'],'Verify inherited action length')
        encoded.append(observed)
    return runtime,profile,encoded


def freeze(c,root,design):
    intake=c.read(root/c.BUNDLE); rows=intake['rows']; review=intake['rights']
    t=c.read(root/TEMPLATE); parent=c.read(root/c.PARENT);replay=c.read(root/c.REPLAY)
    c.check(c.sha256(root/TEMPLATE)==design['template_protocol_sha256'] and c.unchanged(root,t['frozen_files'])
            and c.sha256(root/c.PARENT)==design['parent_protocol_sha256'] and c.sha256(root/c.REPLAY)==design['replay_protocol_sha256']
            and c.sha256(root/c.BUNDLE)==design['intake_sha256'] and t['recipe']==design['recipe'],
            'Require the registered input data, parent, training recipe and replay')
    p=Path(parent['run_directory'])
    evidence=c.audited_training(root/p/'candidate-input-review.json',root/c.PARENT,root/parent['profile_path'],root/p/'integrity.json')
    c.check(evidence.lineage['integrity_sha256']==design['parent_integrity_sha256'] and Path(t['adapter_path'])==p/'private/adapter'
            and all(c.sha256(root/t['adapter_path']/k)==v for k,v in design['parent_adapter_sha256'].items()),'Use the verified 065 checkpoint')
    c.check(c.identity_digest(review)==design['rights_identity_sha256'] and
            c.identity_digest(rows)==review['ordered_rows_sha256'] and c.identity_digest(intake['encoding'])==review['labels_index_sha256']
            and len(rows)==len({r['episode_id'] for r in rows})==design['rows'] and len(rows)%4==0
            and not any(c.verify_private_labels(rows,(str(root),)).values()),'Verify record identity, source review and privacy')
    data,schedule=Path(replay['data_path']),Path(replay['schedule_path'])
    c.check(all(c.sha256(root/x)==replay['frozen_files'][str(x)] for x in (data,schedule)),'Verify actual replay input bytes')
    history={v['id']:v for v in (json.loads(x) for x in (root/data).read_bytes().splitlines())}
    old_labels={r['id']:r for step in c.read(root/schedule) for r in step}
    counts=Counter()
    for r in rows:
        origin=r['provenance'];project=origin['repository'];counts[project]+=1
        c.check(origin['executed'] and origin['split']=='train' and project in evidence.review['sources'],
                'Accept only reviewed, executed training items')
        if r['record_group_kind']=='standalone_function_code':
            c.check(origin['training_allowed'] and origin['revision']==design['source_revisions'][r['language']]
                    and origin['native_tests']>=3 and origin['native_admission_sha256']==review['admission_sha256'],
                    'Bind this pinned module to its successful full suite')
        else:
            c.check(history[r['id']]==r and old_labels[r['id']]['labels_sha256']==intake['encoding'][r['id']]['labels_sha256'],
                    'Replay the exact historical repository action')
    sources={'inherited_065_review_sha256':c.sha256(root/t['parent_review_path']),'original_license_sha256':c.sha256(root/'LICENSE'),
             'source_counts':dict(counts),'intake_rights_sha256':design['rights_identity_sha256'],
             'source_notice_manifest_sha256':c.identity_digest(review['upstream_notices']),
             'order_sha256':c.identity_digest([r['id'] for r in rows])}
    with c.single_writer(root/JOB/'intake.lock'):
        c.preserve(root/c.DATA,rows);c.preserve(root/c.SOURCES,sources)
        tracked=(EXP/'train.py',EXP/'design.json',ENGINE,TEMPLATE,c.BUNDLE,c.SOURCES,c.DATA,data,schedule)
        plan=dict(t,candidate=NAME,kind='native_module_sft_replay',run_directory=str(RUN),data_path=str(c.DATA),
                  sources_path=str(c.SOURCES),expected_records=len(rows),optimizer_updates=len(rows)//4,epochs=1,
                  order_sha256=sources['order_sha256'],frozen_files={**t['frozen_files'],**{str(p):c.sha256(root/p) for p in tracked}})
        _,_,encoded=materialize(c,root,plan,intake)
        plan.update(ids_sha256=c.identity_digest([v['ids'] for v in encoded]),labels_sha256=c.identity_digest([v['labels'] for v in encoded]))
        c.preserve(root/c.PROTOCOL,plan)
    return {'protocol_sha256':c.sha256(root/c.PROTOCOL),'design_sha256':c.sha256(root/EXP/'design.json'),
            'training_records':len(rows),'registered_updates':len(rows)//4,'input_tokens':sum(len(v['ids']) for v in encoded),
            'supervised_tokens':sum(v['supervised_tokens'] for v in encoded),'ids_sha256':plan['ids_sha256'],'labels_sha256':plan['labels_sha256']}


def run(root,phase):
    design=json.loads((root/EXP/'design.json').read_bytes())
    c=configure(root,design)
    if phase=='freeze':return freeze(c,root,design)
    p=c.read(root/c.PROTOCOL);pub=c.read(root/JOB/'publication.json');intake=c.read(root/c.BUNDLE)
    c.check(p['candidate']==NAME and p['recipe']==design['recipe'] and p['run_directory']==str(RUN)
            and c.unchanged(root,p['frozen_files']) and pub['anonymous_files_verified'] and pub['ci_conclusion']=='success'
            and pub['protocol_sha256']==c.sha256(root/c.PROTOCOL),'Only run the publicly frozen training protocol')
    runtime,profile,encoded=materialize(c,root,p,intake)
    c.check(c.identity_digest([v['ids'] for v in encoded])==p['ids_sha256'] and
            c.identity_digest([v['labels'] for v in encoded])==p['labels_sha256'],'Restore exact frozen token IDs and labels')
    if phase=='train':return c.train(root,p,intake['rows'],runtime,profile,encoded)
    return c.audit(root,p,intake['rows'],profile,encoded)


if __name__=='__main__':
    os.umask(0o077)
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('freeze','train','audit'))
    cli.add_argument('--root',type=Path,required=True)
    args=cli.parse_args()
    print(json.dumps(run(args.root.resolve(),args.phase),allow_nan=False),flush=True)
