"""Verify the registered single-call comparison and recompute published native scores."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

from protocol import MODELS


ROOT=Path(__file__).resolve().parent


def panels(rows):
    result={}
    for group in ('seen','new','collection'):
        data={(r['model'],int(r['slot'])):r for r in rows if r['group']==group}
        slots=sorted({i for _,i in data})
        arms=MODELS if group!='collection' else ('065',)
        if set(data)!={(m,i) for m in arms for i in slots}:
            raise ValueError('Incomplete paired native modules')
        passed={m:{i for i in slots if data[m,i]['outcome']=='passed'} for m in arms}
        panel={'tasks':len(slots),'passed':{m:len(passed[m]) for m in arms},
               'outcomes':{m:dict(Counter(data[m,i]['outcome'] for i in slots)) for m in arms}}
        if group!='collection':
            panel['paired_changes']={f'{a}_vs_{b}':{'gains':len(passed[a]-passed[b]),'losses':len(passed[b]-passed[a])}
                                    for a,b in [('065','base'),('072','base'),('072','065')]}
        result[group]=panel
    return result


def main():
    design=json.loads((ROOT/'design.json').read_bytes())
    for name,expected in design['source_sha256'].items():
        assert sha256((ROOT.parents[1]/name).read_bytes()).hexdigest()==expected
    assert sum(design['requests'].values())==design['physical_requests']
    sizes=design['sizes']
    assert sizes['seen']+sizes['new']==design['requests']['base']==design['requests']['072']
    assert sum(sizes.values())==design['requests']['065']
    assert design['optimizer_updates']==design['final_test_accesses']==0
    for group in ('seen','new'):
        assert set(design['selected_languages'][group])=={'python','cpp','javascript'}
        assert len(set(design['selected_languages'][group].values()))==1
    for result in ROOT.glob('results/*/module-scores.csv'):
        with result.open(newline='') as f:rows=list(csv.DictReader(f))
        summary=json.loads((result.parent/'summary.json').read_bytes())
        assert len(rows)==len({(r['model'],r['slot']) for r in rows})==design['physical_requests']
        assert Counter(r['model'] for r in rows)==design['requests']
        assert all(0<int(r['input_tokens'])<=8192 and 0<=int(r['generated_tokens'])<=512 for r in rows)
        calculated=panels(rows)
        assert calculated==summary['panels'] and {k:v['tasks'] for k,v in calculated.items()}==sizes
        for row in rows:
            assert (row['outcome']=='passed')==(int(row['passed_tests'])==int(row['tests']) and row['native_reason']=='completed'
                                                 and int(row['skips'])==0 and int(row['tests_observed'])==int(row['tests']))
        assert summary['final_test_accesses']==summary['optimizer_updates']==0
    print('Verified native generation registration and all available scored panels.')


if __name__=='__main__':
    main()
