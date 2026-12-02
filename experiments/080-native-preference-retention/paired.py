"""Recompute paired gains, regressions and the fixed function gate from anonymous rows."""
import math

SUITES={'initial':6,'composed':12,'independent':9,'fresh':9,'transfer':12}
MODELS=('base','065','080')


def truth(value):
    if str(value) not in ('False','True'):
        raise ValueError('Expected a recorded boolean')
    return str(value)=='True'


def paired(rows, models=MODELS):
    answers={}
    specs={}
    for row in rows:
        suite,i,model=row['suite'],int(row['slot']),row['model']
        key=suite,i,model
        n,v=int(row['cases']),int(row['passed_cases'])
        inputs,outputs=int(row['input_tokens']),int(row['output_tokens'])
        passed,stable=truth(row['passed']),truth(row['native_replay_agrees'])
        t=float(row['generation_seconds'])
        if (suite not in SUITES or not 1<=i<=SUITES[suite] or model not in models or key in answers or row['condition']!='code_only'
                or not 0< inputs <=8192 or not 0<=outputs<=512 or not 0<=v<=n or n<=0 or passed!=(v==n)
                or not math.isfinite(t) or t<=0):
            raise ValueError('Invalid, missing or duplicate model response')
        metadata=row['language'],n,inputs
        if specs.setdefault((suite,i),metadata)!=metadata:
            raise ValueError('Models must receive the same specification with the same token count')
        answers[key]={'passed':passed and stable,'disagreement':not stable,'output':outputs,'seconds':t}
    if set(answers)!={(s,i,m) for s,n in SUITES.items() for i in range(1,n+1) for m in models}:
        raise ValueError('Expected a complete matched panel')
    result={}
    for name, suites in {**{s:(s,) for s in SUITES},'existing':('initial','composed','independent')}.items():
        keys=sorted(key for key in specs if key[0] in suites)
        solved={m:{(s,i) for s,i in keys if answers[s,i,m]['passed']} for m in models}
        totals={m:{'passed':len(solved[m]),'replay_disagreements':sum(answers[s,i,m]['disagreement'] for s,i in keys),
                   'output_tokens':sum(answers[s,i,m]['output'] for s,i in keys),
                   'gpu_generation_seconds':sum(answers[s,i,m]['seconds'] for s,i in keys)} for m in models}
        pairs={}
        for m in models[:-1]:
            gains=len(solved[models[-1]]-solved[m]);losses=len(solved[m]-solved[models[-1]])
            n=gains+losses
            p=min(1.,2*sum(math.comb(n,k) for k in range(min(gains,losses)+1))/2**n) if n else 1.
            pairs[m]={'gains':gains,'regressions':losses,'both_passed':len(solved[m]&solved[models[-1]]),
                      'both_failed':len(keys)-len(solved[m]|solved[models[-1]]),'exact_discordant_two_sided_p':p}
        result[name]={'tasks':len(keys),'models':totals,'candidate_vs':pairs}
    return result


def gate(panels,thresholds):
    return all(panels[s]['models']['080']['passed']>=n for s,n in thresholds.items())


def language_scores(rows):
    """Descriptive breakdown on the same requests; the gate remains defined by cohort."""
    paired(rows)
    observations={(r['suite'],int(r['slot']),r['model']):truth(r['passed']) and truth(r['native_replay_agrees']) for r in rows}
    tags={(r['suite'],int(r['slot'])):r['language'] for r in rows}
    groups={'all':tuple(SUITES),'existing':('initial','composed','independent'),'fresh':('fresh',),'transfer':('transfer',)}
    records=[]
    for cohort,suites in groups.items():
        for language in sorted(set(tags.values())):
            keys=[k for k,l in tags.items() if l==language and k[0] in suites]
            solved={m:{k for k in keys if observations[(*k,m)]} for m in MODELS}
            records.append({'cohort':cohort,'language':language,'tasks':len(keys),'base_passed':len(solved['base']),
                            'parent_passed':len(solved['065']),'candidate_passed':len(solved['080']),
                            'gains_vs_parent':len(solved['080']-solved['065']),'regressions_vs_parent':len(solved['065']-solved['080']),
                            'gains_vs_base':len(solved['080']-solved['base']),'regressions_vs_base':len(solved['base']-solved['080'])})
    return records
