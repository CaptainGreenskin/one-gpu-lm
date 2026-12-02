"""Train the controlled sibling of 094 with the parent's verified successful retention answers."""
import argparse
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path

from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import identity_digest
from one_gpu_lm.evaluation.sandbox import extract_code
from one_gpu_lm.verified.continuation_training import unchanged


NAME = '095-parent-answer-retention'
EXP, JOB, RUN = Path('experiments')/NAME, Path('private')/NAME, Path('runs/q095-parent-answer-retention')
CONTROL = '094-multilingual-repair-sft'
SOURCE = Path('experiments')/CONTROL/'train.py'
CONTROL_JOB = Path('private')/CONTROL
OLD_INTAKE, OLD_PROTOCOL = CONTROL_JOB/'intake.json', CONTROL_JOB/'protocol.json'
DATA, SOURCES, BUNDLE, PROTOCOL, SCOPE = (JOB/n for n in
    ('training.json','sources.json','intake.json','protocol.json','verified-source-scope.json'))


def matched_sources(original, current):
    if original['schedule'] != current['schedule'] or original['verified_examples'] != current['verified_examples']:
        raise ValueError('The schedule or original verified collection changed')
    anchors = {x['slot']:x for x in original['verified_examples']['examples'] if x['role']=='retention'}
    proofs = current['parent_replies']
    if set(proofs) != {str(slot) for slot in anchors} or len(proofs)!=7:
        raise ValueError('Use all seven eligible successful parent answers')
    expected = deepcopy(original['sources'])
    for key in {s['source'] for s in original['schedule'] if s['labels']=='retain'}:
        item = expected[key]
        slot = item['provenance']['slot']
        source, proof = anchors[slot], proofs[str(slot)]
        response, pair = proof['response'], proof['replays']
        if (not source['student_passed'] or identity_digest(response)!=source['student_response_sha256']
                or response['input_tokens_sha256']!=source['prefix_sha256'] or response['hit_generation_limit']
                or len(response['ids'])>512 or response['ids'][-1]!=item['target_ids'][-1]
                or pair[0]!=pair[1] or identity_digest(pair)!=source['native_replays_sha256']
                or not all(pair[0][g]['passed'] for g in ('legacy','additional'))
                or identity_digest(extract_code(response['text']))!=source['student_code_sha256']):
            raise ValueError('The self-distillation target is missing the physical generation or its two passing native replays')
        item['target'], item['target_ids'] = response['text'], response['ids']
        item['provenance']['target_source'] = 'observed_091_passing_generation'
    if expected != current['sources']:
        raise ValueError('An untargeted source changed or a target differs from the witnessed response')


def run(root, phase):
    design = json.loads((root/EXP/'design.json').read_bytes())
    extra = (SOURCE, OLD_INTAKE, OLD_PROTOCOL)
    if any(sha256(root/p)!=design['control_files'][str(p)] for p in extra):
        raise ValueError('Restore the frozen control implementation, intake and token protocol')
    spec = importlib.util.spec_from_file_location('matched_reference_sft', root/SOURCE)
    control = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(control)
    control.NAME, control.EXP, control.JOB, control.RUN = NAME, EXP, JOB, RUN
    control.DATA, control.SOURCES, control.BUNDLE, control.PROTOCOL, control.SCOPE = DATA, SOURCES, BUNDLE, PROTOCOL, SCOPE
    worker, engine = control.workers(root, design)
    old, new, prior = (engine.read(root/p) for p in (OLD_INTAKE, BUNDLE, OLD_PROTOCOL))
    matched_sources(old, new)
    if not unchanged(root, prior['frozen_files']) or prior['recipe']!=design['recipe']:
        raise ValueError('The comparison requires the actual unchanged 094 training inputs')
    original_check, encode = control.checked_sources, worker.materialize

    def check_scope(intake, parent, past, rules):
        original_check(old, parent, past, rules)
        matched_sources(old, intake)

    def encode_matched(c, root, plan, intake):
        rows, encoded, runtime, profile = encode(c, root, plan, intake)
        old_rows, old_encoded, _, _ = encode(c, root, prior, old)
        if (old_rows!=c.read(root/prior['data_path']) or len(rows)!=len(old_rows)
                or identity_digest([v['ids'] for v in old_encoded])!=prior['inputs_sha256']
                or identity_digest([v['labels'] for v in old_encoded])!=prior['labels_sha256']):
            raise ValueError('Reproduce the original 094 optimizer inputs and labels')
        for row, control_row, item, original in zip(rows,old_rows,encoded,old_encoded,strict=True):
            if row['label_mode']=='retain':
                n=original['prefix_tokens']
                if item['prefix_tokens']!=n or item['ids'][:n]!=original['ids'][:n] or row['id']!=control_row['id']:
                    raise ValueError('A retention prefix or its training position changed')
            elif row!=control_row or item!=original:
                raise ValueError('All thirty repair and repository examples must be identical')
        return rows, encoded, runtime, profile

    control.checked_sources, worker.materialize = check_scope, encode_matched
    if phase=='freeze':
        # Keep the shared freezer's record and bind its three additional control inputs in the final protocol.
        control.PROTOCOL = JOB/'shared-freeze.json'
        result = control.freeze(root,worker,engine,design)
        plan = engine.read(root/control.PROTOCOL)
        files = {**plan['frozen_files'], **{str(p):sha256(root/p) for p in (*extra,control.PROTOCOL)}}
        plan.update(kind='verified_parent_answer_retention',frozen_files=files)
        engine.preserve(root/PROTOCOL,plan)
        result['protocol_sha256'] = sha256(root/PROTOCOL)
        return result
    plan, publication = (engine.read(root/p) for p in (PROTOCOL,JOB/'publication.json'))
    if (not unchanged(root,plan['frozen_files']) or publication['protocol_sha256']!=sha256(root/PROTOCOL)
            or not publication['anonymous_files_verified'] or publication['ci_conclusion']!='success'):
        raise ValueError('Use the publicly registered token protocol')
    rows,encoded,runtime,profile = encode_matched(engine,root,plan,new)
    if (rows!=engine.read(root/DATA) or identity_digest([e['ids'] for e in encoded])!=plan['inputs_sha256']
            or identity_digest([e['labels'] for e in encoded])!=plan['labels_sha256']):
        raise ValueError('The actual token streams must match the frozen protocol')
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
