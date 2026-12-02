"""Distill verified teacher programs and replay exact continuations from a restored 27B adapter."""
import argparse
from collections import Counter
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path


NAME = '076-verified-distillation-replay'
EXP = Path('experiments')/NAME
ENGINE = Path('experiments/066-multilingual-function-practice/train.py')
TEMPLATE = Path('private/070-function-epoch-sweep-1/protocol.json')
JOB = Path('private')/NAME
RUN = Path('runs/q076-distilled-replay')
SCOPE = JOB/'verified-source-scope.json'


def engine(root, design):
    path = root/ENGINE
    if sha256(path.read_bytes()).hexdigest() != design['reference_trainer_sha256']:
        raise ValueError('The registered optimizer differs')
    spec = importlib.util.spec_from_file_location('distillation_optimizer',path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.NAME,module.EXP,module.JOB,module.RUN = NAME,EXP,JOB,RUN
    module.DATA,module.SOURCES,module.PROTOCOL,module.BUNDLE = (
        JOB/n for n in ('training.json','sources.json','protocol.json','intake.json'))
    return module


def materialize(c, root, plan, intake):
    from transformers import AutoTokenizer
    from one_gpu_lm.common.tokenization import encode_prefix
    runtime=c.read(root/plan['runtime_path'])
    profile=c.read(root/plan['profile_path'])
    tokenizer=AutoTokenizer.from_pretrained(runtime['model'],local_files_only=True,trust_remote_code=False)
    native=dict(profile,training=dict(profile['training'],dialogue_format=c.validate_policy()['format']))
    encoded=[]
    for row in intake['rows']:
        proof=intake['encoding'][row['id']]
        function=row['record_group_kind']=='standalone_function_code'
        if function and row['target_kind']=='retain_parent_tokens':
            prefix,dialogue=encode_prefix(tokenizer,row['messages'],profile['chat_template_kwargs'],c.validate_policy()['format'])
            suffix=proof['suffix_ids']
            c.check(c.identity_digest(prefix)==proof['prefix_sha256'] and c.identity_digest(suffix)==proof['suffix_sha256']
                    and tokenizer.decode(suffix,skip_special_tokens=True)==row['target']
                    and not set(tokenizer.all_special_ids).intersection(suffix[:-1]), 'Restore the physically successful 065 continuation')
            entry={'ids':prefix+suffix,'labels':[-100]*len(prefix)+suffix,'prefix_tokens':len(prefix),
                   'supervised_tokens':len(suffix),'dialogue':dialogue,'dialogue_format':c.validate_policy()['format']}
            c.check(c.identity_digest(entry['ids'])==proof['ids_sha256'],'Restore the exact parent serving IDs')
        else:
            entry=c.encode_training_example(row,tokenizer,native if function else profile)
        cut=entry['prefix_tokens']
        c.check(0<cut<len(entry['ids'])<=profile['training']['max_sequence_length']
                and entry['labels']==[-100]*cut+entry['ids'][cut:]
                and entry['supervised_tokens']==proof['supervised_tokens']
                and c.identity_digest(entry['labels'])==proof['labels_sha256'], 'Verify every supervised token')
        if function:
            c.check(cut==proof['prefix_tokens'] and entry['ids'][-1]==tokenizer.eos_token_id and entry['supervised_tokens']<=512
                    and len(row['messages'])==1 and row['messages'][0]['role']=='user','Standalone student receives the original question')
            if row['target_kind']=='verified_teacher_code':
                c.check(sha256(row['target'].encode()).hexdigest()==proof['target_sha256'],'Require the independently replayed teacher code')
        else:
            c.check(len(entry['ids'])==proof['tokens'],'Restore the original executed action')
        encoded.append(entry)
    return runtime,profile,encoded


def freeze(c,root,design):
    intake=c.read(root/c.BUNDLE)
    rows,rights=intake['rows'],intake['rights']
    template=c.read(root/TEMPLATE)
    parent=c.read(root/c.PARENT)
    replay=c.read(root/c.REPLAY)
    rules=c.read(root/EXP/'preregistration.json')
    c.check(c.sha256(root/TEMPLATE)==design['template_protocol_sha256'] and c.unchanged(root,template['frozen_files'])
            and c.sha256(root/c.PARENT)==design['parent_protocol_sha256'] and c.sha256(root/c.REPLAY)==design['replay_protocol_sha256']
            and c.sha256(root/c.BUNDLE)==design['intake_sha256'] and c.identity_digest(rights)==design['rights_identity_sha256']
            and c.sha256(root/EXP/'preregistration.json')==design['preregistration_sha256']
            and template['recipe']==rules['recipe']==design['recipe'], 'Require the registered source and training recipe')
    p=Path(parent['run_directory'])
    evidence=c.audited_training(root/p/'candidate-input-review.json',root/c.PARENT,root/parent['profile_path'],root/p/'integrity.json')
    c.check(evidence.lineage['integrity_sha256']==design['parent_integrity_sha256']
            and Path(template['adapter_path'])==p/'private/adapter'
            and all(c.sha256(root/template['adapter_path']/k)==v for k,v in design['parent_adapter_sha256'].items()),
            'Start from the previously evaluated 065 adapter')
    parent_review=c.read(root/template['parent_review_path'])
    c.check(parent_review==evidence.review and not (set(rights['new_source_entries']) & set(parent_review['sources'])),
            'Extend the known source scope only for new pinned training repositories')
    merged={**parent_review['sources'],**rights['new_source_entries']}
    for source in rights['new_source_entries'].values():
        c.check(source['used_records']==0 and source['license']=='MIT' and len(source['revisions'])==1
                and all(h in rights['notices'].values() for h in source['revisions'][0]['notices'].values()),
                'Keep the verified license text for every additional training source')
    seed=dict(parent_review,sources=merged,recorded_release_rights_complete=False)
    data,old_schedule=Path(replay['data_path']),Path(replay['schedule_path'])
    c.check(all(c.sha256(root/n)==replay['frozen_files'][str(n)] for n in (data,old_schedule)), 'Verify immutable repository actions')
    history={r['id']:r for r in (json.loads(line) for line in (root/data).read_bytes().splitlines())}
    old_tokens={r['id']:r for batch in c.read(root/old_schedule) for r in batch}
    kinds=Counter()
    sources=Counter()
    for row in rows:
        origin=row['provenance']
        sources[origin['repository']]+=1
        c.check(origin['executed'] and origin['split']=='train' and origin['repository'] in merged,'Use reviewed training sources')
        if row['record_group_kind']=='standalone_function_code':
            kind=row['target_kind'];kinds[kind]+=1
            c.check(kind in ('verified_teacher_code','retain_parent_tokens') and origin['model_generated']
                    and origin['native_tests']>0 and origin['training_allowed'] and origin['root_notice_sha256'] in rights['notices'].values()
                    and any(x['revision']==origin['revision'] for x in merged[origin['repository']]['revisions']),
                    'Require executable source provenance for each generated function')
        else:
            kinds['action']+=1
            c.check(row==history[row['id']] and intake['encoding'][row['id']]['labels_sha256']==old_tokens[row['id']]['labels_sha256'],
                    'Keep the original repository interaction')
    c.check(kinds['verified_teacher_code']==rights['teacher_programs']==design['teacher_programs']>0
            and kinds['retain_parent_tokens']==rules['retained_programs']==rights['parent_programs']
            and kinds['action']==rights['repository_actions'] and len(rows)==len({r['episode_id'] for r in rows})==design['rows']
            and len(rows)==4*design['updates'] and not any(c.verify_private_labels(rows,(str(root),)).values())
            and c.identity_digest([r['id'] for r in rows])==rights['order_sha256'],'Verify the complete one-pass schedule')
    manifest={'source_counts':dict(sources),'inherited_065_review_sha256':c.sha256(root/template['parent_review_path']),
              'notice_inventory_sha256':c.identity_digest(rights['notices']),'rights_identity_sha256':c.identity_digest(rights),
              'added_sources':rights['new_source_entries'],'teacher_scores_sha256':rights['teacher_scores_sha256'],
              'parent_program_archive_sha256':rights['parent_archive_sha256'],'order_sha256':rights['order_sha256']}
    with c.single_writer(root/JOB/'intake.lock'):
        c.preserve(root/SCOPE,seed)
        c.preserve(root/c.DATA,rows)
        c.preserve(root/c.SOURCES,manifest)
        tracked=(EXP/'train.py',EXP/'preregistration.json',EXP/'design.json',ENGINE,TEMPLATE,SCOPE,c.BUNDLE,c.SOURCES,c.DATA,data,old_schedule)
        plan=dict(template,candidate=NAME,kind='verified_teacher_and_behavior_replay',run_directory=str(RUN),
                  data_path=str(c.DATA),sources_path=str(c.SOURCES),training_review_seed_path=str(SCOPE),
                  expected_records=len(rows),optimizer_updates=design['updates'],epochs=1,order_sha256=rights['order_sha256'],
                  frozen_files={**template['frozen_files'],**{str(p):c.sha256(root/p) for p in tracked}})
        _,_,encoded=materialize(c,root,plan,intake)
        plan.update(ids_sha256=c.identity_digest([e['ids'] for e in encoded]),labels_sha256=c.identity_digest([e['labels'] for e in encoded]))
        c.preserve(root/c.PROTOCOL,plan)
    return {'protocol_sha256':c.sha256(root/c.PROTOCOL),'design_sha256':c.sha256(root/EXP/'design.json'),
            'training_records':len(rows),'registered_updates':plan['optimizer_updates'],
            'supervised_tokens':sum(e['supervised_tokens'] for e in encoded),'input_tokens':sum(len(e['ids']) for e in encoded),
            'ids_sha256':plan['ids_sha256'],'labels_sha256':plan['labels_sha256']}


def run(root,phase):
    design=json.loads((root/EXP/'design.json').read_bytes())
    c=engine(root,design)
    if phase=='freeze':
        return freeze(c,root,design)
    p=c.read(root/c.PROTOCOL)
    public=c.read(root/JOB/'publication.json')
    c.check(p['candidate']==NAME and c.unchanged(root,p['frozen_files']) and public['ci_conclusion']=='success'
            and public['anonymous_files_verified'] and public['protocol_sha256']==c.sha256(root/c.PROTOCOL),'Use the registered tokenized pass')
    intake=c.read(root/c.BUNDLE)
    runtime,profile,encoded=materialize(c,root,p,intake)
    c.check(c.identity_digest([e['ids'] for e in encoded])==p['ids_sha256'] and c.identity_digest([e['labels'] for e in encoded])==p['labels_sha256'],
            'Verify the full token and label stream before use')
    if phase=='train':
        return c.train(root,p,intake['rows'],runtime,profile,encoded)
    # The historical audit seeds per-repository counts from this argument.
    # The frozen scope includes the 065 lineage and zero-count entries for the new MIT sources.
    # Its protocol and integrity hashes still come from the canonical training protocol on disk.
    audit_input=dict(p,parent_review_path=p['training_review_seed_path'])
    return c.audit(root,audit_input,intake['rows'],profile,encoded)


if __name__=='__main__':
    os.umask(0o077)
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('freeze','train','audit'))
    cli.add_argument('--root',type=Path,required=True)
    opt=cli.parse_args()
    print(json.dumps(run(opt.root.resolve(),opt.phase),allow_nan=False),flush=True)
