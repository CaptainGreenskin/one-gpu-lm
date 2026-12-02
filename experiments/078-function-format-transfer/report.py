"""Recompute the matched source-only comparison from the anonymous public scores."""
import csv
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SUITES = {'initial':6, 'composed':12, 'independent':9, 'fresh':9, 'transfer':12}
MODELS = ('base','065')
CONDITIONS = ('original','code_only')


def boolean(value):
    if str(value) not in ('True','False'):
        raise ValueError('Invalid boolean in native measurements')
    return str(value)=='True'


def summarize(rows):
    answers={}
    metadata={}
    input_counts={}
    for row in rows:
        suite,slot=row['suite'],int(row['slot'])
        model,condition=row['model'],row['condition']
        key=(suite,slot,model,condition)
        if (suite not in SUITES or not 1<=slot<=SUITES[suite] or model not in MODELS
                or condition not in CONDITIONS or key in answers):
            raise ValueError('Unknown or duplicate result')
        archived=condition=='original' and suite!='transfer'
        cases,passed_cases=int(row['cases']),int(row['passed_cases'])
        passed=boolean(row['passed'])
        agrees=boolean(row['native_replay_agrees'])
        tokens,inputs=int(row['output_tokens']),int(row['input_tokens'])
        if (row['source']!=('archive' if archived else 'new') or not 0<=passed_cases<=cases or cases<1
                or passed!=(passed_cases==cases) or (row['reason']=='ok')!=passed or not 0<=tokens<=512
                or not 0<inputs<=8192 or (archived and not agrees)):
            raise ValueError('Invalid source, budget or replayed task verdict')
        task=(suite,slot)
        ident=(row['language'],cases)
        if (row['language'] not in ('python','javascript','cpp') or metadata.setdefault(task,ident)!=ident
                or input_counts.setdefault((suite,slot,condition),inputs)!=inputs):
            raise ValueError('Matched requests differ within a condition')
        timing=row['generation_seconds']
        seconds=None if timing in ('',None) else float(timing)
        if (seconds is not None and (not isfinite(seconds) or seconds<=0)) or (seconds is None and not archived):
            raise ValueError('Missing or invalid generation time')
        answers[key]={'passed':passed and agrees,'first_pass':passed,'agrees':agrees,'passed_cases':passed_cases,
                      'tokens':tokens,'inputs':inputs,'seconds':seconds}
    expected={(s,i,m,c) for s,n in SUITES.items() for i in range(1,n+1) for m in MODELS for c in CONDITIONS}
    if set(answers)!=expected or any(input_counts[s,i,'code_only']<=input_counts[s,i,'original'] for s,i in metadata):
        raise ValueError('Both conditions must cover all tasks and the source-only suffix must be present')
    panels={}
    sections={s:(s,) for s in SUITES}
    sections.update(existing=('initial','composed','independent'),all=tuple(SUITES))
    for name,suites in sections.items():
        tasks=sorted(k for k in metadata if k[0] in suites)
        panels[name]={'tasks':len(tasks),'models':{}}
        for model in MODELS:
            scores={}
            for c in CONDITIONS:
                group=[answers[s,i,model,c] for s,i in tasks]
                seconds=[v['seconds'] for v in group if v['seconds'] is not None]
                scores[c]={'solved':sum(v['passed'] for v in group),'first_passes':sum(v['first_pass'] for v in group),
                           'replay_disagreements':sum(not v['agrees'] for v in group),'first_passed_cases':sum(v['passed_cases'] for v in group),
                           'at_output_limit':sum(v['tokens']==512 for v in group),'output_tokens':sum(v['tokens'] for v in group),
                           'input_tokens':sum(v['inputs'] for v in group),'timed_requests':len(seconds),
                           'generation_seconds':sum(seconds)}
            plain={(s,i) for s,i in tasks if answers[s,i,model,'original']['passed']}
            modified={(s,i) for s,i in tasks if answers[s,i,model,'code_only']['passed']}
            scores.update(gains=len(modified-plain),regressions=len(plain-modified))
            panels[name]['models'][model]=scores
    promote=(panels['existing']['models']['065']['code_only']['solved']>=17
             and panels['fresh']['models']['065']['code_only']['solved']>=7)
    return panels,promote


def main():
    repo=ROOT.parents[1]
    d=json.loads((ROOT/'design.json').read_bytes())
    old=json.loads((repo/d['source_format_file']).read_bytes())
    assert old['conditions']==d['conditions'] and d['suite_sizes']==SUITES
    assert d['max_input_tokens']==8192 and d['max_output_tokens']==512 and d['calls_per_task_and_condition']==1
    assert d['historical_original_requests']==72 and d['requests']=={'base':60,'065':60}
    assert d['function_gate']=={'existing':17,'fresh':7} and d['model_generations_at_registration']==0
    assert d['official_final_accesses']==0
    for p,h in d['public_sources_sha256'].items():
        assert sha256((repo/p).read_bytes()).hexdigest()==h
    for file in ROOT.glob('results/*/paired-scores.csv'):
        with file.open(newline='') as stream:
            rows=list(csv.DictReader(stream))
        result=json.loads((file.parent/'summary.json').read_bytes())
        panels,gate=summarize(rows)
        assert (panels,gate)==(result['panels'],result['function_gate_passed'])
        assert len(rows)==192 and result['new_model_requests']==120 and result['archived_model_requests']==72
        assert result['optimizer_updates']==result['official_final_accesses']==0
    print('Verified both fixed formats, paired budgets, cohorts and available results.')


if __name__=='__main__':
    main()
