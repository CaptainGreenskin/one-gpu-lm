"""Keep the upstream test suite and exactly one of its registered additional checks."""
import doctest
import re


def require(condition, message):
    if not condition:
        raise ValueError(message)


def isolate(task):
    old, extended = task['original'],task['extended']
    baseline, suite = old['suite'],extended['suite']
    expected = task['extended_cases'] - task['original_cases']
    language=old['language']
    parts=[]
    if language=='python':
        parser=doctest.DocTestParser()
        first=parser.get_examples(baseline)
        combined=parser.get_examples(suite)
        fields=lambda ex:(ex.source,ex.want,ex.exc_msg,ex.options)
        require([fields(e) for e in first]==[fields(e) for e in combined[:len(first)]],
                'The initial Python examples must match the upstream suite')
        extra=combined[len(first):]
        lines=suite.splitlines(keepends=True)
        for i,e in enumerate(extra):
            end=extra[i+1].lineno if i+1<len(extra) else len(lines)
            text=baseline.rstrip('\n')+'\n\n'+''.join(lines[e.lineno:end])
            tests=parser.get_examples(text)
            require(len(tests)==len(first)+1 and fields(tests[-1])==fields(e),'Preserve exactly one doctest')
            parts.append(dict(old,suite=text,native_examples=len(tests)))
    elif language=='javascript':
        require(suite.startswith(baseline),'The JavaScript additions must follow the complete upstream suite')
        lines=[line for line in suite[len(baseline):].splitlines() if line.strip()]
        for line in lines:
            require(re.match(r'^\s*test\(',line) and line.count('expect(')==1,'One standalone new Jest check required')
            parts.append(dict(old,suite=baseline.rstrip('\n')+'\n'+line+'\n',
                              test_declarations=old['test_declarations']+1,static_expectations=old['static_expectations']+1))
    elif language=='cpp':
        anchor='static void test() {'
        require(baseline.count(anchor)==1,'Expected the registered C++ test entry')
        before,tail=baseline.split(anchor)
        head=before+anchor
        require(tail and suite.startswith(head) and suite.endswith(tail),'The original C++ checks must be intact')
        addition=suite[len(head):-len(tail)].splitlines(keepends=True)
        idx=[i for i,line in enumerate(addition) if re.match(r'^\s*assert\s*\(',line)]
        require(all(addition[i].rstrip().endswith(');') for i in idx),'C++ isolated checks must each occupy one line')
        for selected in idx:
            kept=''.join(line for i,line in enumerate(addition) if i==selected or i not in idx)
            parts.append(dict(old,suite=head+kept+tail,assertions=old['assertions']+1))
    else:
        raise ValueError('Unsupported native test language')
    require(len(parts)==expected,'Reconcile every individual added test with the original paired registry')
    return parts


def native_check(module, task, program, cases, sandboxes, folder):
    key=task['id']
    q={'cohort':'new_sources','language':task['language'],'key':key}
    return module.physical_check(q,program,{key:task},{},None,sandboxes,None,None,{key:cases},folder)


def run(cfg, group):
    from pathlib import Path
    import contract_study as c

    c.initialize()
    questions,bank,boxes=c.setup(cfg)
    out=Path(cfg['grader_directory'])
    records=[]
    state={'phase':'checking','records':records,'dropped':[],'new_model_calls':0,'optimizer_updates':0,'final_test_accesses':0}
    c.atomic_json(out/'status.json',state)
    sample=[]
    if group=='controls':
        for slot,t in enumerate(bank,1):
            sample.append((slot,'reference',t['extended']['target']))
            sample.append((slot,'wrong_control',t['extended']['wrong_control']))
    else:
        require(group=='observed','Unknown isolation mode')
        gpu=Path(cfg['run'])
        past_dir=Path(cfg['official_grader'])
        history=c.generation.read(past_dir/'status.json')
        require(history['phase']=='complete' and len(history['records'])==69,'Require all original measured completions')
        for r in history['records']:
            if not (r['original_pass'] and not r['extended_pass'] and r['repeat_agrees']):
                continue
            m,i=r['model'],r['slot']
            claimfile=c.generation.claim_path(gpu,m,i); claim=c.generation.read(claimfile)
            y,j=c.generation.response_from(gpu,claim['directory'],m,questions[i-1],cfg['design'])
            nativefile=past_dir/'private'/(m+'-'+str(i)+'.json');native=c.generation.read(nativefile)
            code=c.extract_code(y['text'])
            require(native['code']==code and native['claim_sha256']==c.sha256(claimfile)
                    and c.sha256(nativefile)==r['native_receipt_sha256'] and claim['result_sha256']==c.identity_digest(y)
                    and j['payload_sha256']==r['payload_sha256'],'Re-execute the exact original model program')
            sample.append((i,m,code))
    cache={}
    for slot,arm,program in sample:
        t=bank[slot-1];parts=isolate(t)
        code_hash=c.identity_digest(program)
        key=slot,code_hash
        if key not in cache:
            scores=[native_check(c,part,program,t['original_cases']+1,boxes,out) for part in parts]
            cache[key]=scores
        scores=cache[key]
        if arm=='reference':
            require(all(v['passed'] and v['assertions']==t['original_cases']+1 for v in scores),
                    'The verified reference must pass each isolated added case')
        records.append({'slot':slot,'arm':arm,'language':t['extended']['language'],'group':t['group'],'code_sha256':code_hash,
                        'tests':len(parts),'failed_added_offsets':[i for i,v in enumerate(scores,1) if not v['passed']],
                        'native_results_sha256':c.identity_digest(scores)})
        c.atomic_json(out/'status.json',state)
    state.update(phase='complete',unique_native_suite_executions=sum(len(v) for v in cache.values()))
    c.atomic_json(out/'status.json',state)
