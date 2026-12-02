"""Supervise complete repairs and the token spans corresponding to verified program edits."""
import argparse
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import runpy

from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import identity_digest, single_writer
from one_gpu_lm.common.tokenization import encode_prefix
from one_gpu_lm.common.agent_policy import validate_policy
from one_gpu_lm.common.training_encoding import encode_training_example
from one_gpu_lm.models.release_lineage import audited_training
from one_gpu_lm.verified.continuation_training import unchanged


NAME = '085-verified-edit-supervision'
EXP = Path('experiments') / NAME
JOB = Path('private') / NAME
RUN = Path('runs/q085-verified-edit-supervision')
ENGINE = Path('experiments/066-multilingual-function-practice/train.py')
SPAN = Path('experiments/071-correction-span-supervision/train.py')
TEMPLATE = Path('private/070-function-epoch-sweep-1/protocol.json')
RETAINED = Path('private/080-native-preference-retention/protocol.json')
DATA, SOURCES, BUNDLE, PROTOCOL, SCOPE = (JOB / s for s in
    ('training.json', 'sources.json', 'intake.json', 'protocol.json', 'verified-source-scope.json'))


def kernel(root, design):
    for name in (ENGINE, SPAN):
        if sha256(root/name) != design['reused_code_sha256'][str(name)]:
            raise ValueError('The warm-start optimizer or tokenizer edit rule changed')
    spec = importlib.util.spec_from_file_location('warm_start_sft', root/ENGINE)
    engine = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(engine)
    engine.NAME, engine.EXP, engine.JOB, engine.RUN = NAME, EXP, JOB, RUN
    engine.DATA,engine.SOURCES,engine.BUNDLE,engine.PROTOCOL = DATA,SOURCES,BUNDLE,PROTOCOL
    return engine


def materialize(c, root, plan, intake):
    from transformers import AutoTokenizer
    runtime, profile = (c.read(root/plan[k]) for k in ('runtime_path','profile_path'))
    tok = AutoTokenizer.from_pretrained(runtime['model'],local_files_only=True,trust_remote_code=False)
    fmt = validate_policy()['format']
    interval = runpy.run_path(str(root/SPAN))['correction_span']
    bank = {}
    for key, row in intake['sources'].items():
        if row['role'] == 'repository_action':
            e = encode_training_example(row,tok,profile)
            old = row['encoding']
            c.check(identity_digest(e['labels'])==old['labels_sha256'] and len(e['ids'])==old['tokens'] and
                    e['supervised_tokens']==old['supervised_tokens'], 'Restore the exact previously executed repository action')
            bank[key] = {'action': e}
            continue
        prefix,_ = encode_prefix(tok,row['messages'],profile['chat_template_kwargs'],fmt)
        suffix = row.get('target_ids')
        if suffix is None:
            c.check(row['role']=='verified_project_reference', 'Only the verified source reference needs tokenization')
            suffix = tok.encode(row['target']+tok.eos_token,add_special_tokens=False)
        c.check(identity_digest(prefix)==row['prefix_sha256'] and len(prefix)==row['prefix_tokens'] and
                0<len(prefix)<=8192 and 0<len(suffix)<=512 and suffix[-1]==tok.eos_token_id and
                not set(tok.all_special_ids).intersection(suffix[:-1]) and
                tok.decode(suffix,skip_special_tokens=True)==row['target'] and
                len(prefix)+len(suffix)<=profile['training']['max_sequence_length'],
                'Use the precise served prefix and complete, verified source answer')
        ids=prefix+suffix
        full={'ids':ids,'labels':[-100]*len(prefix)+suffix,'prefix_tokens':len(prefix),'supervised_tokens':len(suffix)}
        if 'competing_ids' not in row:
            bank[key]={'retain':full}
            continue
        positions=set()
        for bad in row['competing_ids']:
            c.check(0<len(bad)<=512 and bad[-1]==tok.eos_token_id and bad!=suffix,
                    'Every witnessed error must be distinct and naturally terminated')
            a,b=interval(suffix,bad)
            positions.update(range(a,b))
        chosen=sorted(positions)
        c.check(chosen and ('expected_edit_positions' not in row or chosen==row['expected_edit_positions']),
                'Reproduce the independently tokenized necessary-edit spans')
        labels=[-100]*len(ids)
        for j in chosen:
            labels[len(prefix)+j]=suffix[j]
        bank[key]={'whole':full,'edit':dict(full,labels=labels,supervised_tokens=len(chosen))}
    rows, encoded = [], []
    for i,stage in enumerate(intake['schedule']):
        row=intake['sources'][stage['source']]
        rows.append({'id':f'{i+1:04d}-{row["id"]}-{stage["labels"]}', 'source_id':row['id'],
                     'label_mode':stage['labels'], 'epoch':stage['epoch'], 'messages':row['messages'],
                     'target':row['target'],'provenance':row['provenance'],'record_group_kind':row['record_group_kind']})
        encoded.append(bank[stage['source']][stage['labels']])
    return rows,encoded,runtime,profile


def freeze(c,root,design):
    template,retained=(c.read(root/path) for path in (TEMPLATE,RETAINED))
    intake=c.read(root/BUNDLE)
    rights=intake['review']
    c.check(sha256(root/BUNDLE)==design['intake_sha256'] and identity_digest(rights)==design['review_sha256'] and
            sha256(root/TEMPLATE)==design['sft_template_sha256'] and sha256(root/RETAINED)==design['anchor_template_sha256']
            and unchanged(root,template['frozen_files']) and unchanged(root,retained['frozen_files'])
            and rights['final_test_accesses']==0 and not rights['weights_public']
            and template['recipe']==design['recipe'], 'Bind the reviewed intake and unchanged optimizer source')
    parent=c.read(root/c.PARENT)
    parent_run=Path(parent['run_directory'])
    evidence=audited_training(root/template['parent_review_path'],root/c.PARENT,root/parent['profile_path'],root/parent_run/'integrity.json')
    c.check(parent['revision']==template['revision']==design['revision'] and
            all(sha256(root/template['adapter_path']/name)==checksum==evidence.integrity['adapter_files_sha256'][name]
                for name,checksum in design['parent_adapter_sha256'].items()),'Start from the audited 065 adapter')
    extra=c.read(root/retained['sources_path'])['extra']
    c.check(extra==rights['new_source_entries'] and not set(extra).intersection(evidence.review['sources'])
            and sha256(root/'LICENSE')==rights['project_notice_sha256'],'Match inherited licenses and the added MIT source entries')
    origins={**evidence.review['sources'],**extra}
    project='CaptainGreenskin/one-gpu-lm'
    own=dict(origins[project])
    c.check(own['license']=='MIT' and any(rights['project_notice_sha256'] in rev['notices'].values() for rev in own['revisions']),
            'Recover the existing project MIT notice')
    revision=design['project_notice_revision']
    if revision['revision'] not in {r['revision'] for r in own['revisions']}:
        own['revisions']=[*own['revisions'],revision]
    origins[project]=own
    c.check(all(row['provenance']['repository']==row['repository'] in origins and row['provenance']['executed']
            and row['provenance']['split']=='train' for row in intake['sources'].values()),'Keep all sources in the verified scope')
    rows,encoded,_,_=materialize(c,root,template,intake)
    modes=[r['label_mode'] for r in rows]
    c.check(modes==['whole','edit','retain','action']*rights['updates'] and len(rows)==rights['total_records']
            and Counter(r['provenance']['repository'] for r in rows)==rights['source_counts']
            and all(rows[i]['source_id']==rows[i+1]['source_id'] and encoded[i]['ids']==encoded[i+1]['ids']
                    for i in range(0,len(rows),4)), 'Check every matched full/edit exposure and both retention records')
    seed=dict(evidence.review,sources=origins)
    manifest={'source_counts':rights['source_counts'],'source_084_commit':rights['source_084_commit'],
              'intake_review_sha256':identity_digest(rights),'parent_review_sha256':evidence.review_sha256,
              'extra':extra,'project_notice_revision':revision,'edit_replay_sha256':rights['native_edit_evidence_sha256']}
    with single_writer(root/JOB/'freeze.lock'):
        for path,value in ((DATA,rows),(SOURCES,manifest),(SCOPE,seed)):
            c.preserve(root/path,value)
        files=(EXP/'train.py',EXP/'design.json',ENGINE,SPAN,TEMPLATE,RETAINED,BUNDLE,DATA,SOURCES,SCOPE)
        p=dict(template,candidate=NAME,kind='complete_and_verified_edit_cross_entropy',run_directory=str(RUN),
               data_path=str(DATA),sources_path=str(SOURCES),training_review_seed_path=str(SCOPE),expected_records=len(rows),
               optimizer_updates=rights['updates'],epochs=rights['epochs'],order_sha256=identity_digest([r['id'] for r in rows]),
               inputs_sha256=identity_digest([e['ids'] for e in encoded]),labels_sha256=identity_digest([e['labels'] for e in encoded]),
               frozen_files={**template['frozen_files'],**{str(path):sha256(root/path) for path in files}})
        c.preserve(root/PROTOCOL,p)
    return {'protocol_sha256':sha256(root/PROTOCOL),'design_sha256':sha256(root/EXP/'design.json'),
            'registered_updates':p['optimizer_updates'],'training_records':len(rows),'input_tokens':sum(len(e['ids']) for e in encoded),
            'supervised_tokens':sum(e['supervised_tokens'] for e in encoded),'ids_sha256':p['inputs_sha256'],'labels_sha256':p['labels_sha256'],
            'tokens_by_label_mode':{m:sum(e['supervised_tokens'] for row,e in zip(rows,encoded) if row['label_mode']==m) for m in set(modes)}}


def run(root,phase):
    design=json.loads((root/EXP/'design.json').read_bytes())
    c=kernel(root,design)
    if phase=='freeze':
        return freeze(c,root,design)
    plan,publication=(c.read(root/p) for p in (PROTOCOL,JOB/'publication.json'))
    c.check(publication['protocol_sha256']==sha256(root/PROTOCOL) and publication['anonymous_files_verified'] and
            publication['ci_conclusion']=='success' and unchanged(root,plan['frozen_files']),
            'Verify the frozen protocol and original data')
    rows,encoded,runtime,profile=materialize(c,root,plan,c.read(root/BUNDLE))
    c.check(rows==c.read(root/DATA) and plan['inputs_sha256']==identity_digest([e['ids'] for e in encoded])
            and plan['labels_sha256']==identity_digest([e['labels'] for e in encoded]),'Recreate all training IDs and labels')
    if phase=='train':
        return c.train(root,plan,rows,runtime,profile,encoded)
    return c.audit(root,dict(plan,parent_review_path=plan['training_review_seed_path']),rows,profile,encoded)


if __name__=='__main__':
    os.umask(0o077)
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('freeze','train','audit'))
    cli.add_argument('--root',required=True,type=Path)
    args=cli.parse_args()
    print(json.dumps(run(args.root.resolve(),args.phase),allow_nan=False),flush=True)
