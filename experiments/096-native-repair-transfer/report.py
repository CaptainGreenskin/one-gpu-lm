"""Recompute enrollment and each paired result from the public anonymous records."""
import csv
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import runpy


ROOT=Path(__file__).resolve().parent
RULES=runpy.run_path(str(ROOT/'protocol.py'))


def read(path):
    return json.loads(path.read_bytes())


def csv_rows(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def verify_curve(path, retry):
    cumulative = {'eligible_modules': 0, 'review': 0, 'feedback': 0}
    expected = [cumulative.copy()]
    for module in sorted({r['module'] for r in retry}):
        cumulative['eligible_modules'] += 1
        for row in retry:
            if row['module'] == module:
                cumulative[row['arm']] += int(RULES['passed'](row))
        expected.append(cumulative.copy())
    actual = [{k: int(v) for k, v in r.items()} for r in csv_rows(path)]
    assert actual == expected, 'The curve must reproduce each pair in the declared module order'


def code_changes(baseline, retries):
    originals = {r['module']: r['code_sha256'] for r in baseline}
    counts = {arm: {'same_program': 0, 'changed_but_failed': 0, 'changed_and_passed': 0} for arm in ('review', 'feedback')}
    for row in retries:
        if row['code_sha256'] == originals[row['module']]:
            counts[row['arm']]['same_program'] += 1
        elif RULES['passed'](row):
            counts[row['arm']]['changed_and_passed'] += 1
        else:
            counts[row['arm']]['changed_but_failed'] += 1
    return counts


def validate():
    rules=read(ROOT/'design.json')
    assert rules['max_input_tokens']==8192 and rules['max_output_tokens']==512 and rules['calls_per_attempt']==1
    assert rules['official_final_accesses']==rules['optimizer_updates']==0 and not rules['weights_public']
    source=rules['source_admission']
    assert len(source)==rules['reviewed'] and len({r['module'] for r in source})==len(source)
    assert rules['screened']>=rules['reviewed'] and sum(r['upstream_admitted'] for r in source)==rules['upstream_admitted']
    assert sum(r['reserved'] for r in source)==3
    assert sum(r['upstream_checks'] for r in source if r['upstream_admitted'])==rules['upstream_assertions']
    assert all(0<r['target_tokens']<=512 and r['mutant_rejected'] for r in source if r['upstream_admitted'])
    assert {r['license'] for r in rules['sources'].values()}=={'MIT'}
    for path,want in rules['workers'].items():
        assert sha256((ROOT.parents[1]/path).read_bytes()).hexdigest()==want
    first=ROOT/'baseline-handoff.json'
    if first.exists():
        spec=read(first)['cohorts']['baseline']
        assert spec['model']==rules['model'] and spec['requests']=={spec['model']:len(spec['modules'])}
        assert spec['modules']==[r['module'] for r in spec['source_controls'] if r['accepted']]
        assert {r['module'] for r in spec['source_controls']}=={r['module'] for r in source if r['upstream_admitted']}
        for rec in spec['source_controls']:
            if rec['accepted']:
                assert rec['upstream_reference']=='pass' and rec['extra_reference']=='pass' and rec['upstream_mutant']=='test_failure'
                assert rec['extra_count']==6
    for folder in (ROOT/'results').glob('*/outcomes.csv'):
        summary=read(folder.parent/'summary.json')
        rows=csv_rows(folder)
        for r in rows:
            for key in ('ended','replay_agrees','reserved','hit_limit'):
                assert r[key] in ('True','False')
                r[key]=r[key]=='True'
            for key in ('slot','input_tokens','output_tokens'):
                r[key]=int(r[key])
            assert 0<r['input_tokens']<=8192 and 0<=r['output_tokens']<=512
            assert all(re.fullmatch('[0-9a-f]{64}',r[k]) for k in ('response_sha256','code_sha256','input_tokens_sha256','payload_sha256'))
            assert math.isfinite(float(r['generation_seconds'])) and float(r['generation_seconds'])>=0
            assert not (r['ended'] and r['hit_limit'])
            assert bool(r['diagnostic_kind'])==bool(r['diagnostic_sha256'])
            if r['diagnostic_kind']:
                assert r['arm']=='baseline' and re.fullmatch('[0-9a-f]{64}',r['diagnostic_sha256'])
        direct=[r for r in rows if r['arm']=='baseline']
        retry=[r for r in rows if r['arm']!='baseline']
        initial=read(first)['cohorts']['baseline']
        assert [r['module'] for r in direct]==initial['modules']
        controls=[{k: '' if v is None else str(v) for k,v in r.items()} for r in initial['source_controls']]
        assert csv_rows(folder.parent/'source-controls.csv')==controls
        enrolled={r['module']:r for r in initial['source_controls'] if r['accepted']}
        assert all(r['reserved']==enrolled[r['module']]['reserved'] and r['language']==enrolled[r['module']]['language'] for r in rows)
        assert [r['slot'] for r in direct]==list(range(1,len(direct)+1))
        assert [r['slot'] for r in retry]==list(range(1,len(retry)+1))
        assert summary['counts']==RULES['tally'](direct,retry)
        assert summary['actual_model_calls']==len(rows) and summary['dual_suite_replays']==2*len(rows)
        assert summary['individual_suite_executions']==4*len(rows)
        assert summary['verified_retention_modules']==sum(not r['reserved'] and RULES['passed'](r) for r in direct)
        assert summary['verified_repair_modules']==summary['counts']['unique_verified_repairs']
        assert summary['official_final_accesses']==summary['optimizer_updates']==0 and not summary['weights_public']
        handoff=ROOT/'paired-handoff.json'
        spec=read(handoff)['cohorts']['paired']
        assert spec['model']==rules['model'] and spec['requests']=={rules['model']:len(retry)}
        assert spec['baseline_answers_sha256']==summary['private_answer_archives_sha256']['baseline']
        assert [(r['module'],r['arm']) for r in retry]==[(r['module'],r['arm']) for r in spec['assignments']]
        if retry:
            originals={r['module']:r for r in direct}
            for row,assignment in zip(retry,spec['assignments'],strict=True):
                original=originals[row['module']]
                assert RULES['eligible'](original) and not row['reserved']
                assert assignment['original_response_sha256']==original['response_sha256']
                assert assignment['original_code_sha256']==original['code_sha256']
                expected_diagnostic=original['diagnostic_sha256'] if row['arm']=='feedback' else None
                assert assignment['diagnostic_sha256']==expected_diagnostic
                if RULES['passed'](row):
                    assert row['code_sha256']!=original['code_sha256']
            for i in range(0,len(retry),2):
                a,b=retry[i:i+2]
                arms=['feedback','review'] if RULES['feedback_first'](a['module']) else ['review','feedback']
                assert a['module']==b['module'] and [a['arm'],b['arm']]==arms
        verify_curve(folder.parent/'paired-curve.csv',retry)
        movement=folder.parent/'repair-changes.json'
        if movement.exists():
            audit=read(movement)
            assert audit['code_changes']==code_changes(direct,retry)
            assert audit['outcomes_sha256']==sha256(folder.read_bytes()).hexdigest()
            assert audit['additional_model_calls']==0 and audit['eligible_pairs']==len(retry)//2
        targets=folder.parent/'original-prompt-targets.json'
        if targets.exists():
            audit=read(targets)
            training_rows={r['module']:r for r in direct if not r['reserved']}
            fixed={r['module'] for r in retry if RULES['passed'](r)}
            assert audit['attempts']==len(training_rows)==len(audit['rows'])
            assert {r['module'] for r in audit['rows']}==set(training_rows)
            for item in audit['rows']:
                r=training_rows[item['module']]
                expected='original_passing_student' if RULES['passed'](r) else 'verified_student_repair' if r['module'] in fixed else 'tested_source_reference'
                assert item['source']==expected
                if 'exclusion' not in item:
                    assert item['prefix_sha256']==r['input_tokens_sha256'] and item['input_tokens']==r['input_tokens']
                    assert 0<item['target_tokens']<=512 and all(re.fullmatch('[0-9a-f]{64}',item[k]) for k in ('ids_sha256','labels_sha256','target_ids_sha256'))
            assert audit['admitted_by_source']==dict(Counter(r['source'] for r in audit['rows'] if 'exclusion' not in r))
            assert audit['exclusions']==sum('exclusion' in r for r in audit['rows'])
            assert audit['worker_sha256']==sha256((ROOT/'original_prompt_encoding.py').read_bytes()).hexdigest()
            assert audit['optimizer_updates']==audit['additional_model_calls']==audit['reserved_in_export']==audit['official_final_accesses']==0
        assert all(len(v)==64 for v in summary['private_answer_archives_sha256'].values())


if __name__=='__main__':
    validate()
    print('Verified source eligibility, single-call limits and published paired repair outcomes.')
