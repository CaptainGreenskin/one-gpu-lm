"""Compare complete-answer and correction-span labels on the same positive training sequences."""

import argparse
from collections import Counter
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path


NAME = '071-correction-span-supervision'
EXPERIMENT = Path('experiments') / NAME
ENGINE = Path('experiments/066-multilingual-function-practice/train.py')
TEMPLATE = Path('private/070-function-epoch-sweep-1/protocol.json')
CONDITIONS = ('whole', 'span')


def correction_span(chosen, rejected):
    """Return the half-open edit interval, including the first following retained token."""
    if not chosen or not rejected or chosen[-1] != rejected[-1] or chosen == rejected:
        raise ValueError('Expected two distinct terminated responses with identical EOS')
    prefix = 0
    limit = min(len(chosen),len(rejected))
    while prefix < limit and chosen[prefix] == rejected[prefix]:
        prefix += 1
    common_suffix = 0
    while common_suffix < limit-prefix and chosen[-1-common_suffix] == rejected[-1-common_suffix]:
        common_suffix += 1
    if not common_suffix:
        raise ValueError('Expected a shared terminating suffix')
    return prefix, len(chosen)-common_suffix+1


def configure(root, design, condition):
    if condition not in CONDITIONS:
        raise ValueError('Unregistered supervision condition')
    filename = root / ENGINE
    if sha256(filename.read_bytes()).hexdigest() != design['engine_sha256']:
        raise ValueError('Warm-start trainer changed')
    spec = importlib.util.spec_from_file_location('registered_warm_start',filename)
    c = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c)
    c.NAME, c.EXP = NAME, EXPERIMENT
    c.JOB, c.RUN = Path(f'private/{NAME}-{condition}'), Path(f'runs/q071-{condition}')
    c.DATA, c.SOURCES = c.JOB/'training.json', c.JOB/'sources.json'
    c.BUNDLE, c.PROTOCOL = c.JOB/'intake.json', c.JOB/'protocol.json'
    return c


def schedule(c, template_rows, bank, design):
    actions = [r for r in template_rows if r['record_group_kind'] != 'standalone_function_code']
    templates = {r['id']:r for r in template_rows if r['record_group_kind'] == 'standalone_function_code'}
    c.check(len(bank) == 8 and len(actions) == 16 and c.identity_digest(actions) == design['replay_records_sha256'],
            'Replay the original 16 repository actions with their previous order and sources')
    c.check(len({r['training_slot'] for r in bank}) == len(bank) and bank == sorted(bank,key=lambda r:r['training_slot']),
            'Use distinct verified repairs in enrollment order')
    rows = []
    for index, pair in enumerate(bank):
        original = templates[pair['id']]
        c.check(pair['split'] == 'train' and pair['messages'] == original['messages'] and
                pair['source_provenance'] == original['provenance'] and pair['source_provenance']['training_allowed']
                and pair['source_provenance']['executed'] and pair['source_provenance']['split']=='train'
                and pair['negative_failed_assertions'] > 0, 'Bind each repair to the admitted original plain training request')
        rows.append(dict(original,target=pair['chosen']))
        rows.extend(actions[index*2:index*2+2])
    c.check(len(rows) == len({r['episode_id'] for r in rows}) == 24 and c.identity_digest(rows)==design['training_rows_sha256'],
            'Both arms must see identical positive sequences and repository actions')
    return rows


def materialize(c, root, plan, rows, intake, condition):
    from transformers import AutoTokenizer
    runtime, profile = c.read(root/plan['runtime_path']), c.read(root/plan['profile_path'])
    tokenizer = AutoTokenizer.from_pretrained(runtime['model'],local_files_only=True,trust_remote_code=False)
    native = dict(profile,training=dict(profile['training'],dialogue_format=c.validate_policy()['format']))
    replay = c.read(root/c.REPLAY)
    previous = {r['id']:r for step in c.read(root/replay['schedule_path']) for r in step}
    pairs = {r['id']:r for r in intake['pairs']}
    records = []
    for row in rows:
        pair = pairs.get(row['id'])
        e = c.encode_training_example(row,tokenizer,native if pair else profile)
        ids, start = e['ids'], e['prefix_tokens']
        c.check(0 < start < len(ids) <= profile['training']['max_sequence_length'] and
                e['labels'] == [-100]*start + ids[start:], 'Unexpected assistant label boundary')
        if pair is None:
            old = previous[row['id']]
            c.check(c.identity_digest(e['labels']) == old['labels_sha256'] and len(ids) == old['tokens']
                    and e['supervised_tokens'] == old['supervised_tokens'],'Repository action supervision changed')
        else:
            proof = pair['encoding']
            wrong = c.encode_training_example(dict(row,target=pair['rejected']),tokenizer,native)
            c.check(start == proof['prefix_tokens'] == wrong['prefix_tokens'] and ids[:start] == wrong['ids'][:start]
                    and c.identity_digest(ids[:start]) == pair['matched_prefix_sha256']
                    and c.identity_digest(ids) == proof['chosen_sha256'] and c.identity_digest(wrong['ids']) == proof['rejected_sha256'],
                    'Both encodings must match their archived inputs, weights profile and serving prefix')
            chosen, rejected = ids[start:], wrong['ids'][start:]
            c.check(chosen[-1] == rejected[-1] == tokenizer.eos_token_id and
                    len(chosen) == proof['chosen_tokens'] <= 512 and len(rejected) == proof['rejected_tokens'] <= 512,
                    'Use both complete admitted answers within the generation budget')
            begin, end = correction_span(chosen,rejected)
            if condition == 'span':
                labels = [-100]*len(ids)
                labels[start+begin:start+end] = chosen[begin:end]
                e = dict(e,labels=labels,supervised_tokens=end-begin)
        records.append(e)
    return runtime, profile, records


def freeze(c, root, design, condition):
    t = c.read(root/TEMPLATE)
    parent = c.read(root/c.PARENT)
    intake = c.read(root/c.BUNDLE)
    c.check(c.sha256(root/TEMPLATE) == design['template_protocol_sha256'] and c.unchanged(root,t['frozen_files'])
            and c.sha256(root/c.PARENT) == design['parent_protocol_sha256'] and t['recipe'] == design['recipe']
            and c.sha256(root/c.BUNDLE) == design['intake_sha256'], 'Check the frozen source data and parent protocol')
    c.check(Path(t['adapter_path']) == Path(parent['run_directory'])/'private/adapter'
            and all(c.sha256(root/t['adapter_path']/name)==sha for name,sha in design['parent_adapter_sha256'].items()),
            'Initialize each arm from the same audited 065 tensors')
    bank = intake['pairs']
    c.check(c.identity_digest(bank) == design['encoded_pairs_identity_sha256'] and
            sum(r['native_assertions'] for r in bank) == 784 and
            c.identity_digest(intake['rights']) == design['rights_identity_sha256'] and
            intake['rights']['training_allowed'] and not any(intake['rights']['known_pattern_findings'].values()),
            'Require the complete native eight-pair admission and its reviewed sources')
    rows = schedule(c,c.read(root/t['data_path']),bank,design)
    sources = {'inherited_065_review_sha256':c.sha256(root/t['parent_review_path']),
               'original_license_sha256':c.sha256(root/'LICENSE'),'repair_rights_sha256':design['rights_identity_sha256'],
               'source_counts':dict(Counter(r['provenance']['repository'] for r in rows)),
               'order_sha256':c.identity_digest([r['id'] for r in rows]),'condition':condition}
    c.check(set(sources['source_counts']) <= set(c.read(root/t['parent_review_path'])['sources'])
            and not any(c.verify_private_labels(rows,(str(root),)).values()), 'Require reviewed origins and clean training text')
    with c.single_writer(root/c.JOB/'intake.lock'):
        c.preserve(root/c.DATA,rows)
        c.preserve(root/c.SOURCES,sources)
        tracked = (EXPERIMENT/'train.py',EXPERIMENT/'design.json',ENGINE,TEMPLATE,c.BUNDLE,c.SOURCES,c.DATA)
        plan = dict(t,candidate=NAME,condition=condition,run_directory=str(c.RUN),data_path=str(c.DATA),
                    sources_path=str(c.SOURCES),expected_records=24,optimizer_updates=6,epochs=1,
                    order_sha256=sources['order_sha256'],frozen_files={**t['frozen_files'],**{str(p):c.sha256(root/p) for p in tracked}})
        _,_,encoded = materialize(c,root,plan,rows,intake,condition)
        mask_fingerprint = c.identity_digest([r['labels'] for r in encoded])
        plan.update(labels_sha256=mask_fingerprint,inputs_sha256=c.identity_digest([r['ids'] for r in encoded]))
        c.preserve(root/c.PROTOCOL,plan)
    function_tokens = sum(e['supervised_tokens'] for e,r in zip(encoded,rows) if r['record_group_kind']=='standalone_function_code')
    c.check(function_tokens==design['function_supervised_tokens'][condition], 'Require the preregistered function label budget')
    return {'condition':condition,'protocol_sha256':c.sha256(root/c.PROTOCOL),'design_sha256':c.sha256(root/EXPERIMENT/'design.json'),
            'training_records':len(rows),'input_tokens':sum(len(e['ids']) for e in encoded),
            'supervised_tokens':sum(e['supervised_tokens'] for e in encoded),'function_supervised_tokens':function_tokens,
            'inputs_sha256':plan['inputs_sha256'],'labels_sha256':mask_fingerprint,'registered_updates':6}


def main(root, condition, phase):
    design = json.loads((root/EXPERIMENT/'design.json').read_bytes())
    c = configure(root,design,condition)
    if phase == 'freeze':
        return freeze(c,root,design,condition)
    plan, publication = c.read(root/c.PROTOCOL), c.read(root/c.JOB/'publication.json')
    c.check(plan['candidate'] == NAME and plan['condition'] == condition and plan['run_directory'] == str(c.RUN)
            and publication['protocol_sha256'] == c.sha256(root/c.PROTOCOL) and publication['anonymous_files_verified']
            and publication['ci_conclusion'] == 'success' and c.unchanged(root,plan['frozen_files']),
            'Run the physically and publicly registered condition')
    rows = c.read(root/c.DATA)
    runtime,profile,encoded = materialize(c,root,plan,rows,c.read(root/c.BUNDLE),condition)
    c.check(c.identity_digest([r['ids'] for r in encoded])==plan['inputs_sha256'] and
            c.identity_digest([r['labels'] for r in encoded])==plan['labels_sha256'], 'Require the registered inputs and labels')
    if phase == 'train':
        return c.train(root,plan,rows,runtime,profile,encoded)
    return c.audit(root,plan,rows,profile,encoded)


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('freeze','train','audit'))
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--condition',choices=CONDITIONS,required=True)
    args = parser.parse_args()
    print(json.dumps(main(args.root.resolve(),args.condition,args.phase),allow_nan=False),flush=True)
