"""Train the 095 sibling that uses verified local edits as its ten repair targets."""
import argparse
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path

from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import identity_digest
from one_gpu_lm.verified.continuation_training import unchanged


NAME = '097-localized-repair-targets'
EXP, JOB, RUN = Path('experiments')/NAME, Path('private')/NAME, Path('runs/q097-localized-repair-targets')
SHARED = Path('experiments/094-multilingual-repair-sft/train.py')
RETENTION = Path('experiments/095-parent-answer-retention/train.py')
CONTROL = Path('private/095-parent-answer-retention')
EARLIER = Path('private/094-multilingual-repair-sft/intake.json')
DATA, SOURCES, BUNDLE, PROTOCOL, SCOPE = (JOB/n for n in
    ('training.json','sources.json','intake.json','protocol.json','verified-source-scope.json'))


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_targets(control, bundle, rules):
    packet = bundle['localized']
    export, physical = packet['export'], packet['executions']
    proof = rules['localized_intervention']
    if (identity_digest(export)!=proof['export_content_sha256'] or identity_digest(physical)!=proof['native_content_sha256']
            or physical['phase']!='complete' or physical['dropped'] or physical['final_test_accesses']!=0
            or control['schedule']!=bundle['schedule'] or control['parent_replies']!=bundle['parent_replies']
            or control['verified_examples']!=bundle['verified_examples']):
        raise ValueError('Expected the unchanged control curriculum and its registered physical training-only repairs')
    originals = deepcopy(control['sources'])
    records = {r['slot']:r for r in physical['records']}
    enrolled = {originals[s['source']]['provenance']['slot'] for s in control['schedule'] if s['labels']=='whole'}
    if len(enrolled)!=10 or len(export['pairs'])!=10 or {p['slot'] for p in export['pairs']}!=enrolled or set(records)!=enrolled:
        raise ValueError('Use all ten previously enrolled training errors exactly once')
    for pair in export['pairs']:
        slot = pair['slot']
        source, result = originals['verified-function-'+str(slot)], records[slot]
        provenance = source['provenance']
        observations = result['observations']
        if (pair['split']!='train' or not pair['training_allowed'] or provenance['split']!='train'
                or source['messages']!=pair['messages'] or source['language']!=pair['language']
                or source['prefix_sha256']!=pair['prefix_sha256'] or pair['prefix_sha256']!=result['prefix_sha256']
                or source['competing_ids']!=[pair['actual_wrong_ids']]
                or provenance['student_response_sha256']!=pair['student_response_sha256'] or result['response_sha256']!=pair['student_response_sha256']
                or provenance['source_sha256']!=pair['fixture_source_sha256'] or identity_digest(observations)!=pair['native_evidence_sha256']
                or any(arm['first']!=arm['again'] for arm in observations.values())
                or any(not observations[arm]['first'][g]['passed'] for arm in ('reference','edited') for g in ('legacy','additional'))
                or all(observations['original']['first'][g]['passed'] for g in ('legacy','additional'))
                or identity_digest(pair['target_ids'])!=pair['target_ids_sha256'] or result['edited_ids']!=pair['target_ids']
                or identity_digest(pair['target'])!=result['edited_source_sha256'] or pair['target_ids']==source['target_ids']):
            raise ValueError('Each localized answer must correct the original wrong program on both measured suites')
        source['target'],source['target_ids'] = pair['target'],pair['target_ids']
        provenance.update(target_source='localized_edit_of_observed_091_error',localized_native_sha256=pair['native_evidence_sha256'])
    if originals!=bundle['sources']:
        raise ValueError('A control retention or repository target changed, or a repair differs from its witness')


def run(root, phase):
    rules = json.loads((root/EXP/'design.json').read_bytes())
    protected = (SHARED,RETENTION,EARLIER,CONTROL/'intake.json',CONTROL/'protocol.json')
    if any(sha256(root/p)!=rules['control_files'][str(p)] for p in protected):
        raise ValueError('The matched control trainers, intake or protocol changed')
    common = load(root/SHARED,'native_multilingual_trainer')
    retention = load(root/RETENTION,'verified_retention_control')
    common.NAME,common.EXP,common.JOB,common.RUN = NAME,EXP,JOB,RUN
    common.DATA,common.SOURCES,common.BUNDLE = DATA,SOURCES,BUNDLE
    common.SCOPE,common.PROTOCOL = JOB/'initial-source-scope.json',JOB/'shared-freeze.json'
    encoder,engine = common.workers(root,rules)
    old,control,bundle,prior = (engine.read(root/p) for p in (EARLIER,CONTROL/'intake.json',BUNDLE,CONTROL/'protocol.json'))
    retention.matched_sources(old,control)
    verify_targets(control,bundle,rules)
    if prior['recipe']!=rules['recipe'] or not unchanged(root,prior['frozen_files']):
        raise ValueError('The control labels must reproduce the executed 095 protocol')
    check_original,encode = common.checked_sources,encoder.materialize

    def checked_sources(ignored, parent, lineage, design):
        check_original(old,parent,lineage,design)

    def materialize(kernel, directory, plan, current):
        rows,items,runtime,profile = encode(kernel,directory,plan,current)
        control_rows,control_items,_,_ = encode(kernel,directory,prior,control)
        if (control_rows!=kernel.read(directory/prior['data_path'])
                or identity_digest([x['ids'] for x in control_items])!=prior['inputs_sha256']
                or identity_digest([x['labels'] for x in control_items])!=prior['labels_sha256']):
            raise ValueError('Failed to reconstruct the token stream physically used by the control')
        for new,oldrow,item,before in zip(rows,control_rows,items,control_items,strict=True):
            if new['label_mode'] in ('whole','edit'):
                n = before['prefix_tokens']
                if n!=item['prefix_tokens'] or item['ids'][:n]!=before['ids'][:n] or new['id']!=oldrow['id']:
                    raise ValueError('Only the continuation of a repair may differ')
            elif new!=oldrow or item!=before:
                raise ValueError('Every retention and repository token must match 095')
        return rows,items,runtime,profile

    common.checked_sources,encoder.materialize = checked_sources,materialize
    if phase=='freeze':
        result = common.freeze(root,encoder,engine,rules)
        plan = engine.read(root/common.PROTOCOL)
        seed = engine.read(root/common.SCOPE)
        notice = rules['localized_source_revision']
        origin = seed['sources']['CaptainGreenskin/one-gpu-lm']
        if (notice['revision']!=bundle['review']['localized_commit'] or origin['license']!='MIT'
                or notice['notices']!={'LICENSE':sha256(root/'LICENSE')}):
            raise ValueError('Retain the pinned notice for the project-authored edits')
        if notice['revision'] not in {entry['revision'] for entry in origin['revisions']}:
            origin['revisions'].append(notice)
        engine.preserve(root/SCOPE,seed)
        files = {**plan['frozen_files'],**{str(p):sha256(root/p) for p in (*protected,common.PROTOCOL,SCOPE)}}
        plan.update(kind='matched_localized_repair_targets',training_review_seed_path=str(SCOPE),frozen_files=files)
        engine.preserve(root/PROTOCOL,plan)
        return dict(result,protocol_sha256=sha256(root/PROTOCOL))
    plan,registration = (engine.read(root/p) for p in (PROTOCOL,JOB/'publication.json'))
    if (not unchanged(root,plan['frozen_files']) or registration['protocol_sha256']!=sha256(root/PROTOCOL)
            or not registration['anonymous_files_verified'] or registration['ci_conclusion']!='success'):
        raise ValueError('Only the publicly registered token protocol may run')
    rows,items,runtime,profile = materialize(engine,root,plan,bundle)
    if (rows!=engine.read(root/DATA) or identity_digest([e['ids'] for e in items])!=plan['inputs_sha256']
            or identity_digest([e['labels'] for e in items])!=plan['labels_sha256']):
        raise ValueError('Token-stream drift after registration')
    if phase=='train':
        return engine.train(root,plan,rows,runtime,profile,items)
    return engine.audit(root,dict(plan,parent_review_path=plan['training_review_seed_path']),rows,profile,items)


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('freeze','train','audit'))
    parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(run(args.root.resolve(),args.phase),allow_nan=False),flush=True)
