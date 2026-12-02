"""Evaluate a small training-only source pilot in the offline Linux sandbox."""
from collections import Counter
import gzip
import json
import os
from pathlib import Path
import tempfile

from transformers import AutoTokenizer
from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import atomic_json, identity_digest
from one_gpu_lm.evaluation.sandbox import Sandbox


PY_CHECK = """
import doctest, json, pathlib, sys
sys.path.insert(0, '/work')
import candidate
suite = doctest.DocTestParser().get_doctest(pathlib.Path('suite.txt').read_text(), vars(candidate), 'native', 'upstream', 0)
runner = doctest.DocTestRunner()
result = runner.run(suite, out=lambda s: None)
print(json.dumps({'executed': result.attempted, 'failed': result.failed}))
"""
JS_HOOK = """const fs = require('node:fs');
afterEach(() => fs.appendFileSync('/work/counts.txt', String(expect.getState().assertionCalls) + '\\n'));
"""
CPP_TRACE = """
#include <cstdlib>
#include <iostream>
#undef assert
#define assert(expr) do { std::cerr << "NATIVE_ASSERT_EXECUTED\\n"; if (!(expr)) std::abort(); } while (false)
"""


def read(path):
    return json.loads(path.read_bytes())


def check(test, message):
    if not test:
        raise ValueError(message)


def run_python(sandbox, folder, task, program):
    (folder/'candidate.py').write_text(program)
    (folder/'suite.txt').write_text(task['suite'])
    result=sandbox.execute(folder,['/usr/bin/python3','-B','-I','-c',PY_CHECK],timeout=12)
    check(result['ok'],'python_native_runner')
    score=json.loads(result['stdout'])
    check(score['executed']==task['native_examples'],'python_incomplete_suite')
    return {'passed':score['failed']==0,'assertions_run':score['executed'],'failed_cases':score['failed']}


def run_js(sandbox, folder, task, program):
    name=task['name']
    (folder/'package.json').write_text('{"type":"module"}')
    (folder/(name+'.js')).write_text(program)
    tests=folder/'upstream'
    tests.mkdir()
    original=task['native_import']
    (tests/(name+'.test.js')).write_text(task['suite'].replace(original,original.replace("';",".js';")))
    (folder/'assert-count.cjs').write_text(JS_HOOK)
    config={'rootDir':'/work','testEnvironment':'node','transform':{},'cacheDirectory':'/tmp/jest',
            'setupFilesAfterEnv':['/work/assert-count.cjs']}
    argv=['/node','--experimental-vm-modules','--max-old-space-size=640','/node_modules/jest/bin/jest.js',
          '--config',json.dumps(config),'--ci','--runInBand','--no-cache','--json','--outputFile=/work/report.json',
          '--runTestsByPath','/work/upstream/'+name+'.test.js']
    result=sandbox.execute(folder,argv,timeout=30,node=True)
    check((folder/'report.json').is_file(),'jest_runner')
    score=read(folder/'report.json')
    check(not score.get('numRuntimeErrorTestSuites') and score['numTotalTestSuites']==1 and
          score['numTotalTests']==task['test_declarations'] and score['numPendingTests']==score['numTodoTests']==0,
          'jest_incomplete_suite')
    counts=[int(s) for s in (folder/'counts.txt').read_text().splitlines()]
    check(len(counts)==score['numTotalTests'] and all(n>0 for n in counts),'jest_unexecuted_assertions')
    check(result['ok']==(score['numFailedTests']==0),'jest_contradictory_exit')
    return {'passed':result['ok'],'assertions_run':sum(counts),'failed_cases':score['numFailedTests']}


def run_cpp(sandbox, folder, task, program, arm):
    if arm=='source':
        code=program
    else:
        code=program+'\n'+(CPP_TRACE if arm=='target' else '')+'\n'+task['suite']
    (folder/'suite.cpp').write_text(code)
    compiler=sandbox.execute(folder,['/usr/bin/g++','-std=c++17','-O0','suite.cpp','-o','suite'],timeout=30)
    check(compiler['ok'],'cpp_compile')
    verdict=sandbox.execute(folder,['/work/suite'],timeout=10)
    if not verdict['ok']:
        check('Assertion' in verdict.get('stderr','') and 'failed' in verdict['stderr'],'cpp_nonassert_termination')
    count=verdict.get('stderr','').splitlines().count('NATIVE_ASSERT_EXECUTED') if arm=='target' else None
    return {'passed':verdict['ok'],'assertions_run':count,'failed_cases':int(not verdict['ok'])}


def main():
    assert not os.environ['CUDA_VISIBLE_DEVICES'] and os.environ['HF_HUB_OFFLINE']=='1'
    os.umask(0o077)
    os.nice(8)
    root=Path.cwd()
    stage=root/STAGE
    out=stage/ATTEMPT
    assert sha256(stage/BUNDLE)==BUNDLE_SHA and sha256(stage/ORIGINALS)==ORIGINAL_SHA
    bank=json.loads(gzip.decompress((stage/BUNDLE).read_bytes()))
    original=json.loads(gzip.decompress((stage/ORIGINALS).read_bytes()))
    executor=Path(EXECUTOR_RECEIPT)
    assert sha256(executor)==EXECUTOR_SHA
    node=Path(read(executor)['function_node_path'])
    assert sha256(node)==read(executor)['function_node_sha256']
    runtime=read(root/'private/parent-runtime.json')
    profile_design=read(root/'experiments/032-multifile-completion/evaluation-protocol.json')
    profile=root/profile_design['evaluation_profile_path']
    assert sha256(profile)==profile_design['evaluation_profile_sha256']==PROFILE_SHA
    settings=dict(read(profile),training={})
    tok=AutoTokenizer.from_pretrained(runtime['model'],local_files_only=True,trust_remote_code=False)
    assets=root/JEST_STAGE
    assert sha256(assets/JEST_NAME)==JEST_SHA
    modules=assets/('runner-cache-'+JEST_SHA[:12])/'jest/node_modules'
    assert read(modules/'jest/package.json')['version']=='30.2.0'
    plain=Sandbox(node,virtual_memory_gib=3,process_limit=1024)
    js=Sandbox(node,readonly_mounts=[(modules,'/node_modules')],environment={'HOME':'/tmp','TMPDIR':'/tmp','CI':'1'},process_limit=1024)
    state={'phase':'checking','records':[],'dropped':[],'bundle_sha256':BUNDLE_SHA,'originals_sha256':ORIGINAL_SHA,
           'profile_sha256':PROFILE_SHA,'model_generations':0,'optimizer_updates':0,'final_test_accesses':0}
    atomic_json(out/'status.json',state)
    for task in bank['tasks']:
        assert task['split']=='training' and task['source_revision']==bank['sources'][task['language']]['revision']
        row={'id':task['id'],'language':task['language'],'checks':{}}
        try:
            enc=encode_mixed_example({'record_group_kind':'standalone_function_code','target':task['target'],
                        'messages':[{'role':'user','content':task['prompt']}]},tok,settings)
            row.update(prefix_tokens=enc['prefix_tokens'],target_tokens=enc['supervised_tokens'],
                       labels_sha256=identity_digest(enc['labels']),prefix_sha256=identity_digest(enc['ids'][:enc['prefix_tokens']]))
            check(enc['supervised_tokens']<=512 and 0<enc['prefix_tokens']<=8192 and enc['ids'][-1]==tok.eos_token_id,'token_budget_or_eos')
            for arm,program in [('source',original[task['id']]),('target',task['target']),('wrong_control',task['wrong_control'])]:
                with tempfile.TemporaryDirectory(dir=out) as temp:
                    folder=Path(temp)
                    if task['language']=='javascript':
                        score=run_js(js,folder,task,program)
                    elif task['language']=='python':
                        score=run_python(plain,folder,task,program)
                    else:
                        score=run_cpp(plain,folder,task,program,arm)
                row['checks'][arm]=score
                check(score['passed']==(arm!='wrong_control'),'unexpected_native_verdict_'+arm)
            coverage=row['checks']['target']['assertions_run']
            check(coverage>=3,'insufficient_assertions')
            if task['language']=='cpp':
                check(coverage==task['assertions'],'unexecuted_cpp_assertions')
            elif task['language']=='javascript':
                check(coverage==row['checks']['source']['assertions_run'],'changed_jest_coverage')
            state['records'].append(row)
        except (ValueError,KeyError,OSError) as exc:
            state['dropped'].append(dict(row,reason=str(exc)[:160]))
        atomic_json(out/'status.json',state)
    state['phase']='complete'
    state['languages']=dict(Counter(r['language'] for r in state['records']))
    atomic_json(out/'status.json',state)


if __name__=='__main__':
    main()
