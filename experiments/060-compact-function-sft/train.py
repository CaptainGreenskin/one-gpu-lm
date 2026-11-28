"""Add tested compact functions without dropping any of the 059 training records."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256 as hash_bytes
import json
import os
from pathlib import Path
import runpy
from types import SimpleNamespace

from one_gpu_lm.common.agent_policy import validate_policy
from one_gpu_lm.common.privacy import verify_private_labels
from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import identity_digest, single_writer
from one_gpu_lm.common.training_encoding import encode_training_example
from one_gpu_lm.models.release_lineage import audited_training
from one_gpu_lm.verified import continuation_training as trainer


EXP = Path('experiments/060-compact-function-sft')
JOB = Path('private/060-compact-function-sft')
RUN = Path('runs/q060-function-sft')
PARENT = Path('private/059-verified-function-sft/protocol.json')
PARENT_ENTRY = Path('experiments/059-verified-function-sft/train.py')
ADMISSION = JOB/'function-admission.json'
FIXTURES = JOB/'function-fixtures.json'
DATA = JOB/'data.private.jsonl'
SOURCES = JOB/'source-manifest.json'
SCHEDULE = JOB/'schedule.json'


def read(path):
    return json.loads(path.read_bytes())


def check(valid, message):
    if not valid:
        raise ValueError(message)


def new_records(root, design, runtime, profile, source_notices):
    from transformers import AutoTokenizer

    bundle, proof = read(root/FIXTURES), read(root/ADMISSION)
    canonical = json.dumps(bundle,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()
    check(sha256(root/ADMISSION)==design['function_admission_sha256'] and proof['phase']=='admitted'
          and proof['bundle_sha256']==hash_bytes(canonical).hexdigest()==design['function_bundle_sha256']
          and proof['model_generations']==proof['optimizer_updates']==proof['final_test_accesses']==0
          and bundle['licenses']==source_notices and proof['target_cap']==design['target_cap'],
          'Keep the executed compact-code data, licensed sources and fixed ceiling')
    samples = {row['id']:row for row in bundle['fixtures']}
    verified = {row['id']:row for row in proof['records']}
    counts = Counter(row['language'] for row in samples.values())
    check(len(samples)==len(bundle['fixtures'])==len(proof['records'])==design['added']['records']
          and samples.keys()==verified.keys() and dict(counts)==design['added']['by_language'],
          'Use all admitted standalone tasks exactly once')
    tokenizer = AutoTokenizer.from_pretrained(runtime['model'],local_files_only=True,trust_remote_code=False)
    function_profile = dict(profile,training=dict(profile['training'],dialogue_format=validate_policy()['format']))
    records = {}
    encoded = {}
    for name,sample in samples.items():
        receipt = verified[name]
        source = source_notices[sample['language']]
        check(sample['split']=='train' and sample['language']==receipt['language']
              and source['license']=='MIT' and receipt['checks']==len(sample['cases'])>=4
              and receipt['reference_sha256']==hash_bytes(sample['target'].encode()).hexdigest(),
              'Preserve the executed short reference and the canonical assertion count')
        record = {'id':name,'episode_id':name,'record_group_kind':'standalone_function_code',
                  'messages':[{'role':'user','content':sample['prompt']}],'target':sample['target'],
                  'provenance':{'split':'train','executed':True,'model_generated':False,'family':'exercism',
                                'target_origin':'verified_compact_upstream_reference',
                                'repository':source['repository'].removeprefix('https://github.com/'),
                                'revision':source['revision'],'source_files_sha256':sample['source_files_sha256'],
                                'canonical_path':sample['canonical_path'],'canonical_sha256':sample['canonical_sha256'],
                                'function_admission_sha256':design['function_admission_sha256'],
                                'variant':receipt['variant']}}
        row = encode_training_example(record,tokenizer,function_profile)
        prefix = row['prefix_tokens']
        labels = identity_digest(row['labels'])
        check(labels==receipt['labels_sha256'] and prefix==receipt['input_tokens']
              and 0<row['supervised_tokens']==receipt['supervised_tokens']<=design['target_cap']
              and row['supervised_tokens']<=receipt['original_reference_tokens']
              and row['labels'][:prefix]==[-100]*prefix and row['labels'][prefix:]==row['ids'][prefix:]
              and len(row['ids'])<=profile['training']['max_sequence_length'],
              'Reproduce the exact serving prefix, assistant mask and compact output tokens')
        records[name] = dict(record,encoding_sha256=labels)
        encoded[name] = {**{key:record[key] for key in ('id','episode_id','record_group_kind')},**row}
    return records,encoded


def materialize(root):
    design = read(root/EXP/'design.json')
    parent = read(root/PARENT)
    check(parent['candidate']=='059-verified-function-sft' and sha256(root/PARENT)==design['parent_protocol_sha256']
          and not parent['final_test_opened'] and not parent['weights_public']
          and trainer.unchanged(root,parent['frozen_files']),'Use the exact executed 059 controls')
    entry = runpy.run_path(str(root/PARENT_ENTRY))
    _,runtime,baseline,original,batches,selection,old_sources,_ = entry['inputs'](root)
    check(selection==parent['selection']==design['parent_selection'] and len(original)==436 and len(batches)==52
          and (root/parent['data_path']).read_bytes()==entry['jsonl_bytes'](original)
          and read(root/parent['sources_path'])==old_sources,'Keep all inputs from the previous comparison')
    inserted, short = new_records(root,design,runtime,baseline.profile,old_sources['function_source_notices'])
    by_id = {row['id']:row for row in original}
    check(not inserted.keys()&by_id.keys(),'Do not repeat the original 059 examples as new data')
    positions=defaultdict(list)
    # Shuffle the appended tasks deterministically while retaining each existing batch.
    order=sorted(inserted,key=lambda name:hash_bytes(('060-insert-v1\0'+name).encode()).hexdigest())
    for index,name in enumerate(order):
        positions[1+index*(len(batches)-1)//len(order)].append(name)
    combined=[]
    records=[]
    for step,batch in enumerate(batches):
        extra=positions[step]
        combined.append([*batch,*(short[name] for name in extra)])
        records.extend(by_id[row['id']] for row in batch)
        records.extend(inserted[name] for name in extra)
    check([row for row in records if row['id'] in by_id]==original and len(combined)==52,
          'Keep previous records, masks and optimizer window order')
    flat = [row for batch in combined for row in batch]
    summary = {'records':len(records),'episodes':len({row['episode_id'] for row in records}),
               'input_tokens':sum(len(row['ids']) for row in flat),
               'supervised_tokens':sum(row['supervised_tokens'] for row in flat),
               'target_counts':dict(Counter(row['record_group_kind'] for row in flat)),
               'optimizer_updates':len(combined)}
    check(summary==design['expected_selection'],'The exact expanded training selection differs from its registration')
    sources=dict(baseline.review['sources'])
    added=Counter(row['provenance']['repository'] for row in inserted.values())
    check(added.keys()<=sources.keys(),'Use only the already identified upstream repositories')
    for repo,count in added.items():
        sources[repo]=dict(sources[repo],used_records=sources[repo]['used_records']+count)
    review=dict(baseline.review,sources=sources,known_pattern_findings=verify_private_labels(records,(str(root),)))
    manifest={'parent_source_manifest_sha256':sha256(root/parent['sources_path']),
              'additional_function_bundle_sha256':design['function_bundle_sha256'],
              'sources':sources,'function_source_notices':old_sources['function_source_notices']}
    schedule = [[{'id':row['id'],'labels_sha256':identity_digest(row['labels']),
                  'tokens':len(row['ids']),'supervised_tokens':row['supervised_tokens']} for row in batch]
                for batch in combined]
    inputs = runtime,SimpleNamespace(profile=baseline.profile,recipe=baseline.recipe,review=review),records,combined,summary
    return parent,entry,inputs,manifest,schedule


def freeze(root):
    with single_writer(root/JOB/'inputs.lock'):
        parent,entry,inputs,manifest,schedule=materialize(root)
        records,summary=inputs[2],inputs[-1]
        entry['preserve'](root/DATA,entry['jsonl_bytes'](records))
        entry['preserve'](root/SOURCES,trainer.json_bytes(manifest))
        entry['preserve'](root/SCHEDULE,trainer.json_bytes(schedule))
        paths=(PARENT,PARENT_ENTRY,EXP/'train.py',EXP/'design.json',ADMISSION,FIXTURES,DATA,SOURCES,SCHEDULE)
        plan=dict(parent,candidate=EXP.name,kind='compact_function_sft',run_directory=str(RUN),selection=summary,
                  data_path=str(DATA),sources_path=str(SOURCES),schedule_path=str(SCHEDULE),expected_records=len(records),
                  order_sha256=identity_digest([row['id'] for row in records]),
                  frozen_files={**parent['frozen_files'],**{str(path):sha256(root/path) for path in paths}})
        protocol=root/JOB/'protocol.json'
        entry['preserve'](protocol,trainer.json_bytes(plan))
    return {'protocol_sha256':sha256(protocol),'design_sha256':sha256(root/EXP/'design.json'),
            'data_sha256':sha256(root/DATA),'source_review_sha256':sha256(root/SOURCES),
            'schedule_sha256':sha256(root/SCHEDULE),'order_sha256':plan['order_sha256'],'selection':summary,
            'optimizer_updates':0,'final_test_opened':False}


def execute(root, phase):
    protocol = root/JOB/'protocol.json'
    plan,checksum = read(protocol),sha256(protocol)
    approval = read(root/JOB/'publication.json')
    check(approval['protocol_sha256']==checksum and approval['anonymous_files_verified']
          and approval['ci_conclusion']=='success' and trainer.unchanged(root,plan['frozen_files']),
          'Use the exact verified registration and original record hashes')
    _,entry,inputs,manifest,schedule=materialize(root)
    runtime,baseline,records,batches,summary = inputs
    check(summary==plan['selection'] and (root/DATA).read_bytes()==entry['jsonl_bytes'](records)
          and read(root/SOURCES)==manifest and read(root/SCHEDULE)==schedule,'Rebuild the same executed schedule')
    baseline.review['source_manifest_sha256']=sha256(root/SOURCES)
    if phase=='train':
        return trainer.train(root,plan,checksum,runtime,baseline,records,batches,summary)
    result=trainer.audit(root,plan,checksum,baseline,records,batches,summary)
    output=root/RUN
    audited_training(output/'candidate-input-review.json',protocol,root/plan['profile_path'],output/'integrity.json')
    return result


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('freeze','train','audit'))
    parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args()
    folder=args.root.resolve()
    print(json.dumps(freeze(folder) if args.phase=='freeze' else execute(folder,args.phase),allow_nan=False))
