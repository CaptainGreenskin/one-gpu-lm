"""Recompute enrollment and each paired result from the public anonymous records."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import runpy


ROOT=Path(__file__).resolve().parent
RULES=runpy.run_path(str(ROOT/'protocol.py'))


def read(path):
    return json.loads(path.read_bytes())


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
        with folder.open(newline='') as fh:
            rows=list(csv.DictReader(fh))
        for r in rows:
            for key in ('ended','replay_agrees','reserved','hit_limit'):
                assert r[key] in ('True','False')
                r[key]=r[key]=='True'
            for key in ('slot','input_tokens','output_tokens'):
                r[key]=int(r[key])
            assert 0<r['input_tokens']<=8192 and 0<=r['output_tokens']<=512 and len(r['response_sha256'])==64
        direct=[r for r in rows if r['arm']=='baseline']
        retry=[r for r in rows if r['arm']!='baseline']
        assert [r['module'] for r in direct]==read(first)['cohorts']['baseline']['modules']
        assert summary['counts']==RULES['tally'](direct,retry)
        assert summary['actual_model_calls']==len(rows) and summary['dual_suite_replays']==2*len(rows)
        assert summary['official_final_accesses']==summary['optimizer_updates']==0 and not summary['weights_public']
        handoff=ROOT/'paired-handoff.json'
        if retry:
            spec=read(handoff)['cohorts']['paired']
            assert spec['requests']=={rules['model']:len(retry)}
            assert [(r['module'],r['arm']) for r in retry]==[(r['module'],r['arm']) for r in spec['assignments']]
            for i in range(0,len(retry),2):
                a,b=retry[i:i+2]
                arms=['feedback','review'] if RULES['feedback_first'](a['module']) else ['review','feedback']
                assert a['module']==b['module'] and [a['arm'],b['arm']]==arms
        assert all(len(v)==64 for v in summary['private_answer_archives_sha256'].values())


if __name__=='__main__':
    validate()
    print('Verified source eligibility, single-call limits and published paired repair outcomes.')
