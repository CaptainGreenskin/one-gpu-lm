"""Train a matched 27B LoRA with executed semantic repair examples."""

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


EXP = Path('experiments/062-semantic-repair-sft')
JOB = Path('private/062-semantic-repair-sft')
RUN = Path('runs/q062-semantic-repair-sft')
PARENT = Path('private/060-compact-function-sft/protocol.json')
PARENT_ENTRY = Path('experiments/060-compact-function-sft/train.py')
ADMISSION = JOB/'function-admission.json'
FIXTURES = JOB/'function-fixtures.json'
DATA = JOB/'data.private.jsonl'
SOURCES = JOB/'source-manifest.json'
SCHEDULE = JOB/'schedule.json'
PROJECT = 'CaptainGreenskin/one-gpu-lm'


def read(path):
    return json.loads(path.read_bytes())


def check(valid, message):
    if not valid:
        raise ValueError(message)


def repairs(root, design, runtime, profile, existing, old_manifest):
    from transformers import AutoTokenizer

    bundle, admission = read(root/FIXTURES), read(root/ADMISSION)
    canonical = json.dumps(bundle,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
    check(sha256(root/ADMISSION)==design['function_admission_sha256'] and admission['phase']=='admitted'
          and admission['bundle_sha256']==design['function_bundle_sha256']==hash_bytes(canonical).hexdigest()
          and admission['model_generations']==admission['optimizer_updates']==admission['final_test_accesses']==0
          and admission['target_cap']==bundle['target_cap']==design['target_cap']
          and bundle['function_source_notices']==old_manifest['function_source_notices']
          and bundle['project_license_sha256']==design['project_license']['sha256']==sha256(root/'LICENSE'),
          'Require the exact executed repair records, source notices and budget')
    receipts = {row['id']:row for row in admission['records']}
    records = {}
    encoded = {}
    tokenizer = AutoTokenizer.from_pretrained(runtime['model'],local_files_only=True,trust_remote_code=False)
    objective = dict(profile,training=dict(profile['training'],dialogue_format=validate_policy()['format']))
    for item in bundle['repairs']:
        name = item['id']
        receipt = receipts[name]
        check(item['scope']==receipt['scope'] and item['language']==receipt['language'] and item['split']=='train'
              and item['defect']==receipt['defect'] and 0<2*receipt['mutant_failures']<=receipt['native_assertions']
              and receipt['target_sha256']==hash_bytes(item['target'].encode()).hexdigest()
              and name=='semantic-repair/'+item['parent_id'] and name not in existing and name not in records,
              'Keep the exact mostly-correct negative control and fully verified correction')
        if item['scope']=='licensed_upstream_training':
            before = existing[item['parent_id']]
            check(before['record_group_kind']=='standalone_function_code' and before['target']==item['target']
                  and item['source_provenance']==before['provenance'],
                  'Each upstream repair must use the training-only reference and inherited rights')
            provenance = dict(before['provenance'])
        else:
            check(item['scope']=='original_training' and item['parent_id'] not in existing
                  and item['source_provenance']=={'origin':'original project training example',
                                                 'training_allowed':True,'source_uses_development_fixture':False},
                  'Use only explicitly authored original training fixtures')
            provenance = {'split':'train','executed':True,'model_generated':False,'family':PROJECT,
                          'repository':PROJECT,'revision':design['project_license']['commit'],
                          'original_fixture_sha256':identity_digest(item),
                          'project_license_sha256':design['project_license']['sha256']}
        provenance.update(target_origin='verified_semantic_repair',semantic_defect=item['defect'],
                          failed_assertion_sha256=item['first_failed_assertion_sha256'],
                          repair_admission_sha256=design['function_admission_sha256'],
                          original_training_prompt_id=item['parent_id'])
        record = {'id':name,'episode_id':name,'record_group_kind':'standalone_function_code',
                  'messages':[{'role':'user','content':item['prompt']}],'target':item['target'],
                  'provenance':provenance}
        row = encode_training_example(record,tokenizer,objective)
        labels = identity_digest(row['labels'])
        prefix = row['prefix_tokens']
        check(labels==receipt['labels_sha256'] and prefix==receipt['prefix_tokens']
              and 0<row['supervised_tokens']==receipt['supervised_tokens']<=design['target_cap']
              and len(row['ids'])==receipt['tokens']<=profile['training']['max_sequence_length']
              and row['labels'][:prefix]==[-100]*prefix and row['labels'][prefix:]==row['ids'][prefix:],
              'Rebuild the admitted serving prefix, label mask and supervised code')
        records[name] = dict(record,encoding_sha256=labels)
        encoded[name] = {**{key:record[key] for key in ('id','episode_id','record_group_kind')},**row}
    check(len(records)==len(bundle['repairs'])==len(admission['records'])==design['added']['records']
          and set(records)==set(receipts),'Use the whole frozen repair set')
    return records,encoded


def materialize(root):
    design, parent = read(root/EXP/'design.json'),read(root/PARENT)
    check(parent['candidate']=='060-compact-function-sft' and sha256(root/PARENT)==design['parent_protocol_sha256']
          and not parent['final_test_opened'] and not parent['weights_public']
          and trainer.unchanged(root,parent['frozen_files']), 'Keep the exact 060 training control')
    previous = runpy.run_path(str(root/PARENT_ENTRY))
    _,entry,inputs,old_manifest,old_schedule = previous['materialize'](root)
    runtime,baseline,original,batches,basis = inputs
    check(basis==parent['selection']==design['parent_selection'] and len(original)==471 and len(batches)==52
          and (root/parent['data_path']).read_bytes()==entry['jsonl_bytes'](original)
          and read(root/parent['sources_path'])==old_manifest and read(root/parent['schedule_path'])==old_schedule,
          'Reproduce all old records, optimizer windows and source receipts')
    by_id = {row['id']:row for row in original}
    added, targets = repairs(root,design,runtime,baseline.profile,by_id,old_manifest)
    positions = defaultdict(list)
    order = sorted(added,key=lambda name:hash_bytes(('062-semantic-v1\0'+name).encode()).digest())
    for index,name in enumerate(order):
        positions[1+index*(len(batches)-1)//len(order)].append(name)
    combined, records = [], []
    for step,batch in enumerate(batches):
        combined.append([*batch,*(targets[name] for name in positions[step])])
        records.extend(by_id[row['id']] for row in batch)
        records.extend(added[name] for name in positions[step])
    check([row for row in records if row['id'] in by_id]==original and len(combined)==52,
          'Keep all 060 records in their original optimizer updates')
    flat = [row for batch in combined for row in batch]
    summary = {'records':len(records),'episodes':len({row['episode_id'] for row in records}),
               'input_tokens':sum(len(row['ids']) for row in flat),
               'supervised_tokens':sum(row['supervised_tokens'] for row in flat),
               'target_counts':dict(Counter(row['record_group_kind'] for row in flat)),
               'optimizer_updates':len(combined)}
    check(summary==design['expected_selection'],'The expanded training selection differs from registration')
    sources = dict(baseline.review['sources'])
    counts = Counter(row['provenance']['repository'] for row in added.values())
    check(set(counts)-{PROJECT}<=set(sources) and counts[PROJECT]==design['added']['original_records']>0,
          'Use only reviewed upstream sources and original project fixtures')
    check(PROJECT not in sources,'Original project fixtures are a distinct source')
    sources[PROJECT] = {'license':'MIT','recorded_weight_publication_approval':True,
                        'revisions':[{'revision':design['project_license']['commit'],'parent':None,
                                      'notices':{'LICENSE':design['project_license']['sha256']}}],
                        'used_records':0,'verified_fragment_records':0}
    for repo,count in counts.items():
        sources[repo] = dict(sources[repo],used_records=sources[repo]['used_records']+count)
    review = dict(baseline.review,sources=sources,known_pattern_findings=verify_private_labels(records,(str(root),)))
    manifest = {'parent_source_manifest_sha256':sha256(root/parent['sources_path']),
                'semantic_repair_bundle_sha256':design['function_bundle_sha256'],
                'original_project_license':design['project_license'],'sources':sources,
                'function_source_notices':old_manifest['function_source_notices']}
    schedule = [[{'id':row['id'],'labels_sha256':identity_digest(row['labels']),
                  'tokens':len(row['ids']),'supervised_tokens':row['supervised_tokens']} for row in batch]
                for batch in combined]
    check([[row for row in batch if row['id'] in by_id] for batch in schedule]==old_schedule,
          'Reproduce every prior label mask and optimizer window')
    inputs = runtime,SimpleNamespace(profile=baseline.profile,recipe=baseline.recipe,review=review),records,combined,summary
    return parent,entry,inputs,manifest,schedule


def freeze(root):
    with single_writer(root/JOB/'inputs.lock'):
        parent,entry,inputs,manifest,schedule = materialize(root)
        records,summary = inputs[2],inputs[-1]
        entry['preserve'](root/DATA,entry['jsonl_bytes'](records))
        entry['preserve'](root/SOURCES,trainer.json_bytes(manifest))
        entry['preserve'](root/SCHEDULE,trainer.json_bytes(schedule))
        paths = (PARENT,PARENT_ENTRY,EXP/'train.py',EXP/'design.json',Path('LICENSE'),ADMISSION,FIXTURES,DATA,SOURCES,SCHEDULE)
        plan = dict(parent,candidate=EXP.name,kind='semantic_repair_sft',run_directory=str(RUN),selection=summary,
                    data_path=str(DATA),sources_path=str(SOURCES),schedule_path=str(SCHEDULE),expected_records=len(records),
                    order_sha256=identity_digest([row['id'] for row in records]),
                    frozen_files={**parent['frozen_files'],**{str(path):sha256(root/path) for path in paths}})
        protocol = root/JOB/'protocol.json'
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
    _,entry,inputs,manifest,schedule = materialize(root)
    runtime,baseline,records,batches,summary = inputs
    check(summary==plan['selection'] and (root/DATA).read_bytes()==entry['jsonl_bytes'](records)
          and read(root/SOURCES)==manifest and read(root/SCHEDULE)==schedule,'Rebuild the same executed schedule')
    baseline.review['source_manifest_sha256'] = sha256(root/SOURCES)
    if phase=='train':
        return trainer.train(root,plan,checksum,runtime,baseline,records,batches,summary)
    result = trainer.audit(root,plan,checksum,baseline,records,batches,summary)
    output = root/RUN
    audited_training(output/'candidate-input-review.json',protocol,root/plan['profile_path'],output/'integrity.json')
    return result


if __name__=='__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('freeze','train','audit'))
    parser.add_argument('--root',type=Path,required=True)
    args = parser.parse_args()
    folder = args.root.resolve()
    print(json.dumps(freeze(folder) if args.phase=='freeze' else execute(folder,args.phase),allow_nan=False))
