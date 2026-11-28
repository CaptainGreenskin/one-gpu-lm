"""Add verified standalone function examples to the 058 training batches."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import runpy
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

from one_gpu_lm.common.agent_policy import validate_policy
from one_gpu_lm.common.privacy import verify_private_labels
from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import atomic_json, identity_digest, single_writer, sync_directory
from one_gpu_lm.common.training_encoding import encode_training_example
from one_gpu_lm.models.release_lineage import audited_training
from one_gpu_lm.verified import continuation_training as trainer


EXP = Path('experiments/059-verified-function-sft')
JOB = Path('private/059-verified-function-sft')
RUN = Path('runs/q059-function-sft')
PARENT = Path('private/058-read-history-training/protocol.json')
PARENT_TRAINER = Path('experiments/058-read-history-replay/train.py')
ADMISSION = JOB/'function-admission.json'
EXAMPLES = JOB/'function-fixtures.json'
DATA = JOB/'data.private.jsonl'
SOURCES = JOB/'source-manifest.json'
SCHEDULE = JOB/'schedule.json'
LANGUAGES = ('python', 'javascript', 'cpp')


def read(path):
    return json.loads(path.read_bytes())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def jsonl_bytes(rows):
    return b''.join((json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)+'\n').encode() for row in rows)


def preserve(path, content):
    if not path.exists():
        with NamedTemporaryFile(dir=path.parent) as temporary:
            temporary.write(content)
            temporary.flush()
            os.fsync(temporary.fileno())
            os.link(temporary.name, path)
            sync_directory(path.parent)
    check(not path.is_symlink() and path.read_bytes()==content, 'The frozen training input changed')


def function_examples(root, runtime, profile, design):
    from transformers import AutoTokenizer

    proof, bundle = read(root/ADMISSION), read(root/EXAMPLES)
    serialized = json.dumps(bundle, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    check(proof['phase']=='admitted' and not proof['dropped']
          and proof['model_generations']==proof['optimizer_updates']==proof['final_test_accesses']==0
          and hashlib.sha256(serialized).hexdigest()==proof['bundle_sha256']==design['function_bundle_sha256']
          and sha256(root/ADMISSION)==design['function_admission_sha256'],
          'Use the exact execution-admitted training examples')
    proofs = {row['id']:row for row in proof['records']}
    samples = {row['id']:row for row in bundle['fixtures']}
    check(len(proofs)==len(samples)==len(bundle['fixtures'])==24 and samples.keys()==proofs.keys()
          and Counter(row['language'] for row in samples.values())==dict.fromkeys(LANGUAGES,8)
          and all(row['split']=='train' for row in samples.values()),
          'Use distinct executed training problems across the selected languages')
    rights = bundle['licenses']
    check(rights.keys()=={*LANGUAGES,'problem-specifications'} and
          all(item['license']=='MIT' and hashlib.sha256(item['notice'].encode()).hexdigest()==item['notice_sha256']
              and len(item['revision'])==40 and item['revision']==design['source_revisions'][name]
              for name,item in rights.items()), 'Preserve the reviewed upstream commits and license notices')
    tokenizer = AutoTokenizer.from_pretrained(runtime['model'], local_files_only=True, trust_remote_code=False)
    function_profile = dict(profile, training=dict(profile['training'], dialogue_format=validate_policy()['format']))
    ordered = {language:sorted(r['id'] for r in samples.values() if r['language']==language) for language in LANGUAGES}
    examples = []
    for group in zip(*ordered.values(),strict=True):
        for name in group:
            sample, receipt = samples[name], proofs[name]
            upstream = rights[sample['language']]
            record = {'id':name,'episode_id':name,'record_group_kind':'standalone_function_code',
                      'messages':[{'role':'user','content':sample['prompt']}],'target':sample['target'],
                      'provenance':{'split':'train','executed':True,'model_generated':False,'family':'exercism',
                                    'target_origin':'adapted_upstream_reference',
                                    'repository':upstream['repository'].removeprefix('https://github.com/'),
                                    'revision':upstream['revision'],'source_files_sha256':sample['source_files_sha256'],
                                    'canonical_path':sample['canonical_path'],'canonical_sha256':sample['canonical_sha256'],
                                    'function_admission_sha256':design['function_admission_sha256']}}
            encoded = encode_training_example(record,tokenizer,function_profile)
            prefix = encoded['prefix_tokens']
            check(receipt['checks']==len(sample['cases']) and receipt['checks']>=3
                  and receipt['reference_sha256']==hashlib.sha256(record['target'].encode()).hexdigest()
                  and receipt['labels_sha256']==identity_digest(encoded['labels'])
                  and 0<encoded['supervised_tokens']==receipt['supervised_tokens']<=512
                  and prefix==receipt['input_tokens'] and encoded['labels'][:prefix]==[-100]*prefix
                  and encoded['labels'][prefix:]==encoded['ids'][prefix:]
                  and len(encoded['ids'])<=profile['training']['max_sequence_length'],
                  'The admitted source or standalone assistant labels changed')
            record['encoding_sha256'] = receipt['labels_sha256']
            examples.append((record,{**{key:record[key] for key in ('id','episode_id','record_group_kind')},**encoded}))
    return examples,rights


def inputs(root):
    parent_path, design_path = root/PARENT, root/EXP/'design.json'
    parent, design = read(parent_path), read(design_path)
    check(parent['candidate']=='058-read-history-replay' and sha256(parent_path)==design['parent_protocol_sha256']
          and parent['final_test_opened'] is False and parent['weights_public'] is False
          and trainer.unchanged(root,parent['frozen_files']), 'Preserve the registered 058 experiment')
    load_parent = runpy.run_path(str(root/PARENT_TRAINER))['materialize']
    runtime, baseline, raw, batches, selection = load_parent(root,parent)
    check(selection==parent['selection'] and len(raw)==412 and len(batches)==52,
          'Preserve all 412 repair records and 52 optimizer steps')
    functions, licenses = function_examples(root,runtime,baseline.profile,design)
    # Place one function record after the original records in evenly spaced batches.
    slots = {(i+1)*len(batches)//(len(functions)+1): entry for i,entry in enumerate(functions)}
    check(len(slots)==len(functions) and 0 not in slots, 'Keep the original first training-only reload probe')
    old_records = {row['id']:row for row in raw}
    mixed, records = [], []
    for step, batch in enumerate(batches):
        mixed.append(list(batch))
        records.extend(old_records[row['id']] for row in batch)
        if step in slots:
            record,encoded = slots[step]
            mixed[-1].append(encoded)
            records.append(record)
    retained = [row for row in records if row['record_group_kind']!='standalone_function_code']
    check(retained==raw and len(records)==len({row['id'] for row in records})==436,
          'Keep every 058 repair record and its relative order')
    encoded = [row for batch in mixed for row in batch]
    summary = {'records':len(records),'episodes':len({r['episode_id'] for r in records}),
               'input_tokens':sum(len(row['ids']) for row in encoded),
               'supervised_tokens':sum(row['supervised_tokens'] for row in encoded),
               'target_counts':dict(Counter(row['record_group_kind'] for row in encoded)),
               'optimizer_updates':len(mixed)}
    review = dict(baseline.review, sources=dict(baseline.review['sources']),
                  known_pattern_findings=verify_private_labels(records, (str(root),)))
    for language in LANGUAGES:
        item = licenses[language]
        repository = item['repository'].removeprefix('https://github.com/')
        check(repository not in review['sources'], 'The function sources must be independent of the repair corpus')
        review['sources'][repository] = {'license':item['license'],'revisions':[
            {'revision':item['revision'],'parent':None,'notices':{'LICENSE':item['notice_sha256']}}],
            'used_records':8,'verified_fragment_records':0,'recorded_weight_publication_approval':True}
    source_manifest = {'parent_source_manifest_sha256':sha256(root/parent['sources_path']),
                       'function_bundle_sha256':design['function_bundle_sha256'],
                       'sources':review['sources'],
                       'function_source_notices':licenses}
    schedule = [[{'id':row['id'],'labels_sha256':identity_digest(row['labels']),
                 'tokens':len(row['ids']),'supervised_tokens':row['supervised_tokens']} for row in batch]
                for batch in mixed]
    return parent,runtime,SimpleNamespace(profile=baseline.profile,recipe=baseline.recipe,review=review),records,mixed,summary,source_manifest,schedule


def freeze(root):
    with single_writer(root/JOB/'inputs.lock'):
        parent, _, _, records, _, summary, sources, schedule = inputs(root)
        preserve(root/DATA,jsonl_bytes(records))
        preserve(root/SOURCES,trainer.json_bytes(sources))
        preserve(root/SCHEDULE,trainer.json_bytes(schedule))
        paths = (PARENT,PARENT_TRAINER,EXP/'train.py',EXP/'design.json',ADMISSION,EXAMPLES,DATA,SOURCES,SCHEDULE)
        plan = dict(parent, candidate=EXP.name, kind='verified_function_sft', run_directory=str(RUN),
                    data_path=str(DATA), sources_path=str(SOURCES), schedule_path=str(SCHEDULE),
                    selection=summary,expected_records=summary['records'],order_sha256=identity_digest([r['id'] for r in records]),
                    frozen_files={**parent['frozen_files'],**{str(path):sha256(root/path) for path in paths}})
        protocol = root/JOB/'protocol.json'
        preserve(protocol,trainer.json_bytes(plan))
    return {'protocol_sha256':sha256(protocol),'design_sha256':sha256(root/EXP/'design.json'),
            'data_sha256':sha256(root/DATA),'source_review_sha256':sha256(root/SOURCES),
            'schedule_sha256':sha256(root/SCHEDULE),'order_sha256':plan['order_sha256'],'selection':summary,
            'optimizer_updates':0,'final_test_opened':False}


def execute(root, phase):
    path = root/JOB/'protocol.json'
    plan, checksum = read(path), sha256(path)
    publication = read(root/JOB/'publication.json')
    check(publication['protocol_sha256']==checksum and publication['anonymous_files_verified']
          and publication['ci_conclusion']=='success' and trainer.unchanged(root,plan['frozen_files']),
          'Use the executable public registration and original frozen inputs')
    _, runtime, baseline, records, batches, summary, sources, schedule = inputs(root)
    check(summary==plan['selection'] and (root/DATA).read_bytes()==jsonl_bytes(records)
          and read(root/SOURCES)==sources and read(root/SCHEDULE)==schedule,
          'Repeat exact record, label and batch-order verification before use')
    baseline.review['source_manifest_sha256'] = sha256(root/SOURCES)
    if phase=='train':
        return trainer.train(root,plan,checksum,runtime,baseline,records,batches,summary)
    evidence = trainer.audit(root,plan,checksum,baseline,records,batches,summary)
    out = root/RUN
    audited_training(out/'candidate-input-review.json',path,root/plan['profile_path'],out/'integrity.json')
    return evidence


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('freeze','train','audit'))
    parser.add_argument('--root',type=Path,required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    print(json.dumps(freeze(root) if args.phase=='freeze' else execute(root,args.phase),allow_nan=False))
