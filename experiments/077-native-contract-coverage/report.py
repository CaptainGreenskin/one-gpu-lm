"""Recompute paired native-test coverage and model costs from public numeric records."""
from collections import Counter
import csv
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path


ROOT=Path(__file__).resolve().parent
MODELS=('base','065','076')
GROUPS=('implementation','repair')


def flag(x):
    if str(x) not in ('True','False'):raise ValueError('Boolean field required')
    return str(x)=='True'


def summarize(rows,design):
    seen={};identities={}
    for r in rows:
        m=r['model'];i=int(r['slot']);g=r['group']
        if (m not in MODELS or i not in range(1,design['tasks']+1) or g not in GROUPS or (m,i) in seen
                or r['language'] not in ('python','cpp','javascript') or not 0<int(r['input_tokens'])<=design['max_input_tokens']
                or not 0<=int(r['output_tokens'])<=design['max_output_tokens'] or not isfinite(float(r['generation_seconds']))
                or float(r['generation_seconds'])<=0):
            raise ValueError('Invalid or repeated model request')
        ident=g,r['language'],int(r['input_tokens'])
        if identities.setdefault(i,ident)!=ident:raise ValueError('Input differs between paired requests')
        original,extended,repeat=(flag(r[k]) for k in ('original_pass','extended_pass','rechecked'))
        if repeat!=(original or extended):raise ValueError('Repeat each pair with any passing suite')
        agrees=flag(r['repeat_agrees']) if repeat else None
        if not repeat and r['repeat_agrees'] not in ('',None):raise ValueError('Unexpected repeat result')
        seen[m,i]={'original':original,'extended':extended,'stable':agrees,'group':g,'seconds':float(r['generation_seconds']),
                   'cap':flag(r['hit_generation_limit'])}
    if set(seen)!={(m,i) for m in MODELS for i in range(1,design['tasks']+1)} or Counter(v[0] for v in identities.values())!=design['groups']:
        raise ValueError('All three arms must complete on the entire registered panel')
    panels={}
    for g in (*GROUPS,'all'):
        panels[g]={}
        for m in MODELS:
            sub=[s for (model,_),s in seen.items() if model==m and (g=='all' or s['group']==g)]
            panels[g][m]={'tasks':len(sub),'original_passes':sum(s['original'] for s in sub),'extended_passes':sum(s['extended'] for s in sub),
                'stable_pass_both':sum(bool(s['stable'] and s['original'] and s['extended']) for s in sub),
                'stable_original_only':sum(bool(s['stable'] and s['original'] and not s['extended']) for s in sub),
                'stable_extended_only':sum(bool(s['stable'] and not s['original'] and s['extended']) for s in sub),
                'discordant_rechecks':sum(s['stable'] is False for s in sub),'at_output_limit':sum(s['cap'] for s in sub),
                'generation_seconds':sum(s['seconds'] for s in sub)}
    return panels


def main():
    d=json.loads((ROOT/'design.json').read_bytes());repo=ROOT.parents[1]
    for p,h in d['public_sources_sha256'].items():
        assert sha256((repo/p).read_bytes()).hexdigest()==h
    assert d['requests']=={m:23 for m in MODELS} and d['groups']=={'implementation':18,'repair':5}
    assert d['original_cases']==172 and d['extended_cases']==253 and d['max_output_tokens']==512
    assert d['model_calls_at_registration']==d['new_official_final_accesses']==0
    for file in ROOT.glob('results/*/paired-scores.csv'):
        with file.open(newline='') as stream:rows=list(csv.DictReader(stream))
        result=json.loads((file.parent/'summary.json').read_bytes())
        assert result['panels']==summarize(rows,d) and result['physical_requests']==len(rows)==69
        assert result['optimizer_updates']==result['official_final_accesses']==0
    print('Verified paired suite coverage, generation budgets and available results.')


if __name__=='__main__':
    main()
