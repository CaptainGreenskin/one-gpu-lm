"""Count individual native examples passed within each already-graded development task."""
import csv
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
from paired import MODELS, SUITES, paired


def coverage(rows):
    paired(rows)
    by_key={(r['suite'],int(r['slot']),r['model']):r for r in rows}
    groups={'all':tuple(SUITES),'existing':('initial','composed','independent'),
            'fresh':('fresh',),'transfer':('transfer',)}
    result={}
    for label,suites in groups.items():
        keys=[(s,i) for s in suites for i in range(1,SUITES[s]+1)]
        sums={m:sum(int(by_key[s,i,m]['passed_cases']) for s,i in keys) for m in MODELS}
        changes=[]
        for s,i in keys:
            parent,child=(by_key[s,i,m] for m in ('065','080'))
            p,c=int(parent['passed_cases']),int(child['passed_cases'])
            if p!=c:
                changes.append({'suite':s,'slot':i,'language':child['language'],'parent':p,'candidate':c,'cases':int(child['cases'])})
        result[label]={'tasks':len(keys),'cases':sum(int(by_key[s,i,'080']['cases']) for s,i in keys),
                       'passed_cases':sums,'changed_task_counts':changes}
    return result


if __name__=='__main__':
    for p in sorted(ROOT.glob('results/*/case-coverage.json')):
        with (p.parent/'paired-scores.csv').open(newline='') as stream:
            actual=coverage(list(csv.DictReader(stream)))
        if actual!=json.loads(p.read_bytes()):
            raise ValueError('Case totals differ from the public paired score table')
        print('Verified development case counts',actual['all']['passed_cases'])
