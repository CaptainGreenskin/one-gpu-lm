"""One matched review and feedback generation per enrolled native training failure."""
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
from time import time

from one_gpu_lm.common.agent_policy import validate_policy
from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import atomic_json, gpu_lock_path, identity_digest, single_writer, utc
from one_gpu_lm.common.telemetry import Telemetry
from one_gpu_lm.common.tokenization import encode_prefix
from one_gpu_lm.models.verify import verify_model
from one_gpu_lm.serving.receipt_client import generate_once, payload_sha256, request_identity
from one_gpu_lm.serving.request_journal import RequestJournal
from one_gpu_lm.verified.resilient_backend_control import JournalBackend
from feedback import ARMS, payload, select
from generate import read


def save_once(path, value):
    if path.exists():
        if read(path)!=value:
            raise ValueError('A previously frozen collection artifact changed')
    else:
        atomic_json(path,value)


def registered_runtime(config):
    root=Path.cwd()
    sys.path.insert(0,str(root/'experiments/039-release-development'))
    from run import reference_protocol
    common=reference_protocol(root)
    parent=config['parent_design']
    if (common['evaluation_profile_sha256']!=parent['evaluation_profile_sha256'] or
            sha256(root/common['evaluation_profile_path'])!=parent['evaluation_profile_sha256'] or
            sha256(root/'private/stage.json')!=config['stage_sha256']):
        raise ValueError('The registered evaluation runtime changed')
    return root,common,read(root/'private/parent-runtime.json')


def prepare(config):
    from transformers import AutoTokenizer

    os.umask(0o077)
    root,common,runtime=registered_runtime(config)
    native=Path(config['training_bundle'])
    capture=Path(config['capture'])
    status=read(capture/'status.json')
    selected_file=capture/'private/selection.json'
    if (status['phase']!='complete' or status['selection_sha256']!=config['selection_sha256']
            or sha256(selected_file)!=config['selection_sha256'] or sha256(native)!=config['training_bundle_sha256']):
        raise ValueError('Use the original completed training-only replay cohort')
    frozen=read(selected_file)
    tasks=json.loads(gzip.decompress(native.read_bytes()))['tasks']
    by_slot={t['slot']:t for t in tasks}
    rows=[]
    for task in tasks:
        slot=task['slot'];path=capture/'private/first-answers'/f'{slot:03d}.json'
        if (task['split']!='train' or not task['training_allowed']
                or sha256(path)!=frozen['first_answers_sha256'][str(slot)]):
            raise ValueError('A reserved or unwitnessed training answer was supplied')
        rows.append(read(path))
    selected=select(rows)
    if selected!=frozen['slots']:
        raise ValueError('Recovery enrollment differs from its registered policy')
    answers={r['slot']:r for r in rows}
    tokenizer=AutoTokenizer.from_pretrained(runtime['model'],local_files_only=True,trust_remote_code=False)
    profile=read(root/common['evaluation_profile_path'])
    formatting=validate_policy()['format']
    requests=[];excluded=[]
    for position,slot in enumerate(selected):
        task,row=by_slot[slot],answers[slot]
        if (row['id']!=task['id'] or row['assistant_sha256']!=identity_digest(row['assistant_answer'])
                or row['observation_sha256']!=identity_digest(row['observation'])):
            raise ValueError('The shared first answer or observed error changed')
        variants=[]
        # Alternate which treatment runs first while keeping each task paired.
        for arm in (ARMS if position%2==0 else tuple(reversed(ARMS))):
            call=payload(task['prompt'],row['assistant_answer'],row['observation'],arm)
            ids,_=encode_prefix(tokenizer,call['messages'],profile['chat_template_kwargs'],formatting)
            variants.append({'arm':arm,'slot':slot,'language':task['language'],'initial_outcome':row['outcome'],
                             'initial_claim_sha256':row['claim_sha256'],'payload':call,'payload_sha256':payload_sha256(call),
                             'input_tokens':len(ids),'input_tokens_sha256':identity_digest(ids)})
        if variants[0]['payload']['messages'][:2]!=variants[1]['payload']['messages'][:2]:
            raise ValueError('Both variants must share the original prompt and first answer')
        if any(not 0<v['input_tokens']<=8192 for v in variants):
            excluded.append(slot)
        else:
            requests.extend(variants)
    work=Path(config['preparation']);work.mkdir(mode=0o700,parents=True,exist_ok=True)
    with single_writer(work/'prepare.lock'):
        dataset=work/'requests.private.json'
        save_once(dataset,requests)
        plan={'phase':'enrolled','selected':len(selected),'paired_tasks':len(requests)//2,'physical_requests':len(requests),
              'excluded_context_limit':len(excluded),'excluded_slots':excluded,'selection_sha256':sha256(selected_file),
              'requests_sha256':sha256(dataset),'profile_sha256':common['evaluation_profile_sha256'],
              'repair_code_sha256':config['repair_code_sha256'],'optimizer_updates':0,'model_generations':0,'final_test_accesses':0}
        save_once(work/'enrollment.json',plan)
    return plan


def key(request):
    return '074-native-repair-'+request['arm']+f"-{request['slot']:03d}"


def response_from(run, directory, request, parent):
    if not directory or Path(directory).name!=directory:
        raise ValueError('Unexpected backend identity')
    backend=run/'private/backends'/directory
    health=read(backend/'served-artifact.json')
    tensors={k:v for k,v in parent['adapter_files_sha256']['065'].items() if k.endswith('.safetensors')}
    if (health['adapter'] is not True or health['adapter_sha256']!=tensors or health['model_id']!=parent['model_id']
            or health['revision']!=parent['revision'] or health['profile_sha256']!=parent['evaluation_profile_sha256']):
        raise ValueError('The served repair model differs from the registered parent')
    rid=request_identity(key(request),1)
    receipt=RequestJournal(backend/'requests').status(rid)
    if (receipt['state']!='completed' or receipt['unknown_generation_cost']
            or receipt['payload_sha256']!=request['payload_sha256'] or receipt['payload_sha256']!=payload_sha256(request['payload'])):
        raise ValueError('Use each original completed request exactly once')
    result=receipt['result']
    if (result.get('error') or not result['adapter'] or result['input_tokens_sha256']!=request['input_tokens_sha256']
            or result['input_tokens']!=request['input_tokens'] or not 0<=result['generated_tokens']==len(result['ids'])<=512):
        raise ValueError('The generation used a different input or output allowance')
    return result,receipt


def run(config):
    os.umask(0o077)
    root,common,runtime=registered_runtime(config)
    from recovery import served_weight_hashes
    from run import effective
    work=Path(config['preparation']);gpu=Path(config['repair_run']);parent=config['parent_design']
    plan=read(work/'enrollment.json')
    input_file=work/'requests.private.json'
    if (sha256(input_file)!=plan['requests_sha256'] or sha256(work/'enrollment.json')!=config['enrollment_sha256']
            or plan['physical_requests']!=2*plan['paired_tasks'] or plan['selection_sha256']!=config['selection_sha256']
            or plan['repair_code_sha256']!=config['repair_code_sha256']):
        raise ValueError('Require the witnessed enrollment before GPU use')
    requests=read(input_file)
    prior=read(Path(config['parent_run'])/'status.json')
    if prior['phase']!='complete' or prior['counts']!=parent['requests']:
        raise ValueError('The original 073 GPU experiment must finish first')
    private=gpu/'private';claims=private/'claims';claims.mkdir(parents=True,mode=0o700,exist_ok=True)
    history=private/'journals.json';journals=read(history) if history.exists() else []
    status=gpu/'status.json'
    old=read(status) if status.exists() else {}
    if old and old['enrollment_sha256']!=config['enrollment_sha256']:
        raise ValueError('Resume the original recovery inputs')
    state={'phase':'loading','started_utc':old.get('started_utc',utc()),'enrollment_sha256':config['enrollment_sha256'],
           'checked_pairs':0,'counts':{a:0 for a in ARMS},'optimizer_updates':0,'final_test_accesses':0,'weights_public':False}
    atomic_json(status,state)
    telemetry=Telemetry(gpu/'telemetry.csv','native-training-repairs')
    try:
        with single_writer(gpu_lock_path()):
            processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
            if processes.strip():
                raise RuntimeError('A different process is using the registered GPU')
            verify_model(runtime['model'],root/common['model_manifest_path'],read(root/common['evaluation_profile_path']))
            handoff=root/'private/comparison-065/function-diagnostic-protocol.json'
            if sha256(handoff)!=parent['comparison_protocol_sha256']['065']:
                raise ValueError('The original 065 adapter handoff changed')
            transfer=read(handoff);files=transfer['all_adapter_files_sha256']
            if any(files[k]!=v for k,v in parent['adapter_files_sha256']['065'].items()):
                raise ValueError('Use the independently restored 065 weights')
            protocol=effective(dict(common,adapter_directory=transfer['adapter_directory'],
                                    all_adapter_files_sha256=files,adapter_sha256=served_weight_hashes(files)),'candidate')
            backend=JournalBackend(root,gpu,runtime,protocol,[])
            backend.number=max((int(d.name.split('-')[0]) for d in (private/'backends').glob('[0-9][0-9][0-9][0-9]-*') if d.is_dir()),default=0)
            socket=None
            telemetry.start()
            try:
                for i,request in enumerate(requests,1):
                    rid=request_identity(key(request),1)
                    previous=[d for d in journals if (private/'backends'/d/'requests'/rid).exists()]
                    if len(previous)>1:
                        raise ValueError('Multiple physical receipts for one treatment')
                    if previous:
                        directory=previous[0]
                    else:
                        if socket is None:
                            socket=backend.ensure('student',time()+600)
                            directory=backend.journal_path.parent.name
                            journals.append(directory);atomic_json(history,journals)
                        directory=backend.journal_path.parent.name
                        generate_once(socket,backend.journal_path,key(request),1,request['payload'],180,180)
                    answer,receipt=response_from(gpu,directory,request,parent)
                    claim={'directory':directory,'request_id':rid,'result_sha256':identity_digest(answer),
                           'payload_sha256':receipt['payload_sha256']}
                    save_once(claims/(key(request)+'.json'),claim)
                    state['counts'][request['arm']]+=1
                    state.update(phase='generating',checked_pairs=i)
                    atomic_json(status,state)
                if socket is not None:
                    backend.check_exclusive()
            finally:
                backend.stop()
                state['telemetry']=telemetry.stop()
        if state['checked_pairs']!=plan['physical_requests'] or any(n!=plan['paired_tasks'] for n in state['counts'].values()):
            raise ValueError('Account for every paired recovery attempt')
        state.update(phase='complete',finished_utc=utc())
        atomic_json(status,state)
    except BaseException as exc:
        state.update(phase='failed',error_type=type(exc).__name__)
        atomic_json(status,state)
        raise
