"""Compare two archived programs on narrow, reviewed contract probes in fresh offline sandboxes."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import atomic_json, identity_digest, single_writer
from one_gpu_lm.evaluation.sandbox import Sandbox


def run_program(box, parent, task, source):
    with TemporaryDirectory(dir=parent) as name:
        folder = Path(name)
        if task['language'] == 'cpp':
            (folder/'candidate.hpp').write_text(source)
            (folder/'probe.cpp').write_text(task['harness'])
            build = box.execute(folder, ['/usr/bin/g++','-std=c++17','-O0','probe.cpp','-o','probe'], timeout=30)
            if not build['ok']:
                raise ValueError('The standalone C++ witness failed to compile')
            run = box.execute(folder, ['/work/probe'], timeout=10)
        elif task['language'] == 'python':
            (folder/'candidate.py').write_text(source)
            (folder/'probe.py').write_text(task['harness'])
            run = box.execute(folder, ['/usr/bin/python3','-I','-B','/work/probe.py'], timeout=10)
        else:
            raise ValueError('No contract probe registered in this language')
        if not run['ok']:
            raise ValueError('A contract probe did not return its case vector')
        outcome = json.loads(run['stdout'])
        if (not isinstance(outcome,list) or len(outcome)!=task['case_count']
                or any(type(value) is not bool for value in outcome)):
            raise ValueError('Every registered check must return one Boolean')
        return outcome


def measure(tasks, expected, executor, executor_hash, directory):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or os.environ.get('HF_HUB_OFFLINE')!='1':
        raise ValueError('Use the registered offline CPU grader')
    if identity_digest(tasks)!=expected or sha256(executor)!=executor_hash:
        raise ValueError('The witness inputs or native executor changed')
    runtime=json.loads(executor.read_bytes())
    node=Path(runtime['function_node_path'])
    if sha256(node)!=runtime['function_node_sha256']:
        raise ValueError('The native sandbox runtime changed')
    box=Sandbox(node,virtual_memory_gib=3,process_limit=1024)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    result=directory/(expected+'.json')
    with single_writer(directory/'witness.lock'):
        if not result.exists():
            rows=[]
            for task in tasks:
                row={'module':task['module'],'harness_sha256':identity_digest(task['harness']),'semantic_cases':task['semantic_cases']}
                for role in ('original','target'):
                    code=task[role]
                    first=run_program(box,directory,task,code)
                    again=run_program(box,directory,task,code)
                    if first!=again:
                        raise ValueError('The two fresh executions disagree')
                    row[role]={'source_sha256':identity_digest(code),'first':first,'again':again}
                rows.append(row)
            atomic_json(result,{'rows':rows,'inputs_sha256':expected,'executor_sha256':executor_hash,
                                'model_calls':0,'optimizer_updates':0,'official_final_accesses':0})
        return json.loads(result.read_bytes())
