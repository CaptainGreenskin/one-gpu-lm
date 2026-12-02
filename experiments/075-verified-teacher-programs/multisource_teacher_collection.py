"""Collect a frozen pair of local teacher generations with one durable receipt per request."""
from pathlib import Path
import json
import os
import subprocess
import sys
from time import time

from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import atomic_json, gpu_lock_path, identity_digest, single_writer, utc
from one_gpu_lm.common.telemetry import Telemetry
from one_gpu_lm.models.verify import verify_model
from one_gpu_lm.serving.receipt_client import generate_once, payload_sha256, request_identity
from one_gpu_lm.serving.request_journal import RequestJournal
from one_gpu_lm.verified.resilient_backend_control import JournalBackend


def read(path):
    return json.loads(Path(path).read_bytes())


def label(q):
    return 'multisource-teacher-'+str(q['task_index'])+'-'+q['mode']


def keep(path,value):
    if path.exists():
        if read(path)!=value:raise ValueError('Existing teacher receipt changed')
    else:atomic_json(path,value)


def checked_input(cfg):
    for path,expected in [(cfg['profile'],cfg['profile_sha256']),(cfg['requests'],cfg['requests_sha256']),
                          (cfg['previous_gate'],cfg['previous_gate_sha256']),(cfg['design'],cfg['design_sha256'])]:
        if sha256(Path(path))!=expected:raise ValueError('A registered input changed')
    gate=read(cfg['previous_gate'])
    design=read(cfg['design'])
    rows=read(cfg['requests'])
    if (gate['function_gate_passed'] or gate['final_test_accesses']!=0 or design['teacher_profile_sha256']!=cfg['profile_sha256']
            or design['requests_sha256']!=cfg['requests_sha256'] or design['physical_requests']!=len(rows)):
        raise ValueError('The previous development decision or teacher enrollment does not match')
    unique=set()
    for r in rows:
        k=r['task_index'],r['mode']
        p=r['payload']
        if (k in unique or r['mode'] not in ('direct','low') or p['generation_mode']!=r['mode']
                or p['max_input_tokens']!=design['maximum_input_tokens'] or p['max_new_tokens']!=design['maximum_teacher_tokens']
                or p['operation']!='generate' or payload_sha256(p)!=r['payload_sha256'] or not 0<r['prefix_tokens']<=p['max_input_tokens']):
            raise ValueError('Invalid or repeated teacher payload')
        unique.add(k)
    if unique!={(i,m) for i in range(1,design['paired_training_tasks']+1) for m in ('direct','low')}:
        raise ValueError('Every training task needs both teacher modes')
    for i in range(0,len(rows),2):
        a,b=rows[i:i+2]
        if (a['payload']['messages']!=b['payload']['messages'] or a['task_index']!=b['task_index']
                or a['cohort']!=b['cohort'] or a['key']!=b['key'] or a['prefix_sha256']==b['prefix_sha256']):
            raise ValueError('Modes must see the same messages with the intended distinct template')
    return rows


def witnessed(run,directory,q,cfg):
    if Path(directory).name!=directory:raise ValueError('Unexpected backend directory')
    backend=Path(run)/'private/backends'/directory
    health=read(backend/'served-artifact.json')
    if (health['adapter'] or health['adapter_sha256'] or health['model_id']!=cfg['model_id']
            or health['revision']!=cfg['revision'] or health['profile_sha256']!=cfg['profile_sha256']):
        raise ValueError('Both teacher variants must use the identical unmodified local checkpoint')
    rid=request_identity(label(q),1)
    journal=RequestJournal(backend/'requests').status(rid)
    if journal['state']!='completed' or journal['unknown_generation_cost'] or journal['payload_sha256']!=q['payload_sha256']:
        raise ValueError('Unresolved or mismatched physical teacher generation')
    y=journal['result'];s=y['separation']
    if (y.get('error') or y['adapter'] or y['input_tokens_sha256']!=q['prefix_sha256'] or y['input_tokens']!=q['prefix_tokens']
            or not 0<y['generated_tokens']==len(y['ids'])<=q['payload']['max_new_tokens'] or s['generation_mode']!=q['mode']
            or s['action_tokens']+s['thought_tokens']+s['unclassified_tokens']!=y['generated_tokens']):
        raise ValueError('Physical serving tokens or thought/action accounting differ')
    return y,journal


def run(cfg):
    os.umask(0o077)
    rows=checked_input(cfg)
    root=Path.cwd();run_dir=Path(cfg['run'])
    sys.path.insert(0,str(root/'experiments/039-release-development'))
    from run import effective,reference_protocol
    common=reference_protocol(root);original=read(root/common['evaluation_profile_path'])
    teacher=read(cfg['profile']);runtime=read(root/'private/parent-runtime.json')
    if (teacher['model_id'],teacher['revision'])!=(original['model_id'],original['revision']):
        raise ValueError('The registered local teacher has a different base')
    protocol=effective(dict(common,evaluation_profile_path=cfg['profile'],evaluation_profile_sha256=cfg['profile_sha256']),'base')
    claims=run_dir/'private/claims';claims.mkdir(mode=0o700,parents=True,exist_ok=True)
    status=run_dir/'status.json'
    old=read(status) if status.exists() else {}
    if old and old['design_sha256']!=cfg['design_sha256']:raise ValueError('Cannot mix teacher collections')
    state={'phase':'loading','design_sha256':cfg['design_sha256'],'started_utc':old.get('started_utc',utc()),
           'checked_pairs':0,'counts':{'direct':0,'low':0},'optimizer_updates':0,'final_test_accesses':0}
    atomic_json(status,state)
    telemetry=Telemetry(run_dir/'telemetry.csv','training-only-teacher')
    try:
        with single_writer(gpu_lock_path()):
            if subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip():
                raise RuntimeError('GPU is in use')
            verify_model(runtime['model'],root/common['model_manifest_path'],original)
            backend=JournalBackend(root,run_dir,runtime,protocol,[])
            location=run_dir/'private/backends'
            existing=sorted(p for p in location.glob('[0-9][0-9][0-9][0-9]-base') if p.is_dir())
            backend.number=max((int(p.name.split('-')[0]) for p in existing),default=0)
            socket=None
            telemetry.start()
            try:
                for index,q in enumerate(rows,1):
                    rid=request_identity(label(q),1)
                    matches=[p for p in existing if (p/'requests'/rid).exists()]
                    if len(matches)>1:raise ValueError('Multiple physical receipts for one teacher request')
                    if matches:
                        directory=matches[0].name
                    else:
                        if socket is None:
                            socket=backend.ensure('base',time()+600)
                            existing.append(backend.journal_path.parent)
                        directory=backend.journal_path.parent.name
                        generate_once(socket,backend.journal_path,label(q),1,q['payload'],480,300)
                    y,journal=witnessed(run_dir,directory,q,cfg)
                    keep(claims/(label(q)+'.json'),{'directory':directory,'request_id':rid,'result_sha256':identity_digest(y),
                                                      'payload_sha256':journal['payload_sha256']})
                    state['counts'][q['mode']]+=1
                    state.update(phase='generating',checked_pairs=index)
                    atomic_json(status,state)
                if socket is not None:backend.check_exclusive()
            finally:
                backend.stop()
                state['telemetry']=telemetry.stop()
        state.update(phase='complete',finished_utc=utc())
        atomic_json(status,state)
    except BaseException as exc:
        state.update(phase='failed',error_type=type(exc).__name__)
        atomic_json(status,state)
        raise
