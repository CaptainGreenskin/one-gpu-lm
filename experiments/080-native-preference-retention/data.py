"""Tokenize physical training evidence and bind the exact starting adapter."""
from collections import Counter
import json
from pathlib import Path

from one_gpu_lm.common.agent_policy import validate_policy
from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import atomic_json, identity_digest, single_writer
from one_gpu_lm.common.tokenization import encode_prefix
from one_gpu_lm.common.training_encoding import encode_training_example
from one_gpu_lm.models.adapter_bundle import FILES
from one_gpu_lm.models.release_lineage import audited_training
from one_gpu_lm.verified.continuation_training import unchanged
from objective import schedule, token_positions


NAME = '080-native-preference-retention'
EXP = Path('experiments') / NAME
JOB = Path('private') / NAME
RUN = Path('runs/q080-native-preference-retention')
PARENT = Path('private/065-observed-function-dpo/protocol.json')
REPLAY = Path('private/062-semantic-repair-sft/protocol.json')
DATA, SOURCES, INTAKE, PROTOCOL = (JOB / n for n in ('training.json','sources.json','intake.json','protocol.json'))


def read(path):
    return json.loads(path.read_bytes())


def check(value, message):
    if not value:
        raise ValueError(message)


def preserve(path, data):
    if not path.exists():
        atomic_json(path, data)
    check(read(path) == data, 'Keep the original registered training evidence')


def materialize(root, plan, rows):
    from transformers import AutoTokenizer
    runtime, profile = (read(root / plan[k]) for k in ('runtime_path','profile_path'))
    tok = AutoTokenizer.from_pretrained(runtime['model'], local_files_only=True, trust_remote_code=False)
    fmt = validate_policy()['format']
    native = dict(profile, training=dict(profile['training'], dialogue_format=fmt))
    results = {}
    for row in rows:
        result = {}
        if row['kind'] == 'repository':
            item = encode_training_example(row, tok, profile)
            expected = row['encoding']
            check(identity_digest(item['labels']) == expected['labels_sha256']
                  and len(item['ids']) == expected['tokens'] and item['supervised_tokens'] == expected['supervised_tokens'],
                  'Executed repository action differs from its historical encoding')
            ids, cut = item['ids'], item['prefix_tokens']
        else:
            prefix, _ = encode_prefix(tok, row['messages'], profile['chat_template_kwargs'], fmt)
            suffix = row['response_ids']
            cut = len(prefix)
            check(identity_digest(prefix) == row['prefix_sha256'] and cut == row['prefix_tokens'] and 0 < cut <= 8192
                  and 0 < len(suffix) < 512 and suffix[-1] == tok.eos_token_id
                  and tok.decode(suffix, skip_special_tokens=True) == row['served_text'],
                  'Restore the precise 065 serving prefix and its physical output IDs')
            ids = prefix + suffix
            if row['kind'] == 'correction':
                good = encode_training_example(row,tok,native)
                p = row['provenance']
                check(identity_digest(good['labels']) == p['reference_labels_sha256']
                      and good['prefix_tokens'] == cut and good['ids'][:cut] == prefix
                      and good['supervised_tokens'] == p['reference_tokens'] <= 512 and good['ids'][-1] == tok.eos_token_id
                      and ids != good['ids'], 'Bind the preferred full native reference on the same prompt')
                result['rejected'] = ids
                ids = good['ids']
        check(0 < cut < len(ids) <= profile['training']['max_sequence_length'], 'Sequence exceeds the training profile')
        result.update(ids=ids, prefix=cut)
        results[row['id']] = result
    return runtime, profile, results


def counts(row, encoded, recipe):
    cut, ids = encoded['prefix'], encoded['ids']
    if row['kind'] == 'correction':
        other = len(encoded['rejected'])
        return len(ids) + other, len(ids) + other - 2 * cut
    return len(ids), len(token_positions(cut, len(ids), recipe['anchor_positions']))


def ordered(batches):
    return [key for step in batches for group in ('correction', 'program', 'repository') for key in step[group]]


def freeze(root):
    from check_objective import check_probabilities
    check_probabilities()
    design, rules = (read(root / EXP / n) for n in ('design.json','preregistration.json'))
    intake = read(root / INTAKE)
    rows, rights = intake['rows'], intake['rights']
    recipe = rules['recipe']
    check(sha256(root/INTAKE) == design['intake_sha256'] and identity_digest(rights) == design['rights_sha256']
          and sha256(root/EXP/'preregistration.json') == design['rules_sha256']
          and dict(Counter(r['kind'] for r in rows)) == rights['counts'] == design['counts']
          and rights['source_commit'] == design['source_commit'] and rights['rows'] == len(rows)
          and rights['final_test_accesses'] == 0 and rights['weights_public'] is False, 'Bind the verified training source selection')
    parent, replay = read(root/PARENT), read(root/REPLAY)
    run = Path(parent['run_directory'])
    parent_review, integrity, adapter = run/'candidate-input-review.json', run/'integrity.json', run/'private/adapter'
    lineage = audited_training(root/parent_review, root/PARENT, root/parent['profile_path'], root/integrity)
    target = rules['parent_adapter_sha256']
    check(sha256(root/PARENT) == design['parent_protocol_sha256'] and sha256(root/REPLAY) == design['replay_protocol_sha256']
          and lineage.lineage['integrity_sha256'] == design['parent_integrity_sha256'] and unchanged(root,parent['frozen_files'])
          and rules['revision'] == parent['revision'] == rights['base_revision']
          and all(sha256(root/adapter/k)==target[k]==lineage.integrity['adapter_files_sha256'][k] for k in FILES),
          'Start from the measured and independently restored 065 adapter')
    data, old_schedule = (Path(replay[k]) for k in ('data_path','schedule_path'))
    check(all(sha256(root/p) == replay['frozen_files'][str(p)] for p in (data,old_schedule)), 'Historical action bytes differ')
    history={r['id']:r for r in (json.loads(line) for line in (root/data).read_bytes().splitlines())}
    old={r['id']:r for batch in read(root/old_schedule) for r in batch}
    extra=rights['new_source_entries']
    check(not set(extra).intersection(lineage.review['sources']), 'New pinned source already exists in the parent scope')
    merged={**lineage.review['sources'],**extra}
    for source in extra.values():
        check(source['license']=='MIT' and source['used_records']==0 and all(
            h in rights['notices'].values() for rev in source['revisions'] for h in rev['notices'].values()),
            'Resolve every added source notice')
    for row in rows:
        p=row['provenance']
        check(p['split']=='train' and p['executed'] and row['repository']==p['repository'] in merged,
              'Use training-only material with execution evidence')
        if row['kind']=='repository':
            original=history[row['id']]
            check(all(original[k]==row[k] for k in ('messages','target','record_group_kind','provenance'))
                  and all(row['encoding'][k]==old[row['id']][k] for k in row['encoding']),
                  'Recover the original repository action exactly')
        else:
            check(any(rev['revision']==p['revision'] for rev in merged[p['repository']]['revisions'])
                  and p['root_notice_sha256'] in rights['notices'].values(), 'Commit or source notice differs')
            if 'verdict' in p:
                check(p['response_ids_sha256']==identity_digest(row['response_ids']) and p['replays']==2
                      and p['verdict']['outcome']==('test_failure' if row['kind']=='correction' else 'pass'),
                      'Bind native status and physical response IDs')
    groups=schedule(rows,recipe['pairs_per_update'])
    provenance={'source_counts':rights['source_counts'],'rights_sha256':design['rights_sha256'],
                'notice_archive_sha256':rights['notice_archive_sha256'],'native_program_archive_sha256':rights['native_program_archive_sha256'],
                'source_commit':rights['source_commit'],'extra':extra,'parent_review_sha256':sha256(root/parent_review)}
    with single_writer(root/JOB/'plan.lock'):
        preserve(root/DATA,rows)
        preserve(root/SOURCES,provenance)
        runtime_keys=('model_id','revision','runtime_path','profile_path','environment_path','model_manifest_path','expected_trainable_parameters')
        plan={k:parent[k] for k in runtime_keys}
        tracked=[PARENT,REPLAY,parent_review,integrity,INTAKE,SOURCES,DATA,data,old_schedule,
                 *(adapter/k for k in FILES),*(EXP/k for k in ('objective.py','check_objective.py','data.py','train.py','design.json','preregistration.json')),
                 'one_gpu_lm/training/decision_preference.py']
        indexed={r['id']:r for r in rows}
        occurrences=ordered(groups)
        plan.update(candidate=NAME,kind='native_preference_with_parent_bucket_kl',schema_version=1,
                    run_directory=str(RUN),data_path=str(DATA),sources_path=str(SOURCES),adapter_path=str(adapter),
                    parent_review_path=str(parent_review),recipe=recipe,batches=groups,optimizer_updates=len(groups),
                    expected_records=len(occurrences),order_sha256=identity_digest(occurrences),
                    frozen_files={**parent['frozen_files'],**{str(p):sha256(root/p) for p in tracked}},
                    final_test_opened=False,weights_public=False)
        _,_,encoded=materialize(root,plan,rows)
        plan['ids_sha256']=identity_digest(encoded)
        places=[counts(indexed[k],encoded[k],recipe) for k in occurrences]
        plan['labels_sha256']=identity_digest([[k,encoded[k]['prefix'],*m] for k,m in zip(occurrences,places,strict=True)])
        preserve(root/PROTOCOL,plan)
    return {'protocol_sha256':sha256(root/PROTOCOL),'design_sha256':sha256(root/EXP/'design.json'),'training_records':len(occurrences),
            'registered_updates':len(groups),'input_tokens':sum(p[0] for p in places),'supervised_tokens':sum(p[1] for p in places),
            'ids_sha256':plan['ids_sha256'],'labels_sha256':plan['labels_sha256']}
