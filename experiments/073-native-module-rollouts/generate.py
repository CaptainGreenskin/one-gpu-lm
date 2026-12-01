"""Run the registered single-turn prompts, retaining private generation receipts."""
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import atomic_json, gpu_lock_path, identity_digest, single_writer, utc
from one_gpu_lm.common.telemetry import Telemetry
from one_gpu_lm.models.verify import verify_model
from one_gpu_lm.serving.receipt_client import generate_once, payload_sha256, request_identity
from one_gpu_lm.serving.request_journal import RequestJournal
from one_gpu_lm.verified.resilient_backend_control import JournalBackend
from protocol import MODELS, payload


def read(path):
    return json.loads(Path(path).read_bytes())


def expected_tasks(tasks, model):
    return [task for task in tasks if model == '065' or task['group'] != 'collection']


def key(model, slot):
    return f'native-073-{model}-{slot:03d}'


def claim_path(run, model, slot):
    return run / 'private' / 'claims' / f'{model}-{slot:03d}.json'


def response_from(run, directory, model, task, design):
    folder = run / 'private' / 'backends' / directory
    if folder.parent != run/'private'/'backends' or directory != Path(directory).name:
        raise ValueError('Unexpected backend directory')
    health = read(folder/'served-artifact.json')
    tensors = {k:v for k,v in design['adapter_files_sha256'].get(model, {}).items() if k.endswith('.safetensors')}
    if (health['model_id'] != design['model_id'] or health['revision'] != design['revision']
            or health['profile_sha256'] != design['evaluation_profile_sha256']
            or health['adapter'] != (model != 'base') or health['adapter_sha256'] != tensors):
        raise ValueError('The served weights or decoding profile changed')
    journal = RequestJournal(folder/'requests')
    rid = request_identity(key(model, task['slot']), 1)
    receipt = journal.status(rid)
    if (receipt['state'] != 'completed' or receipt['unknown_generation_cost']
            or receipt['payload_sha256'] != payload_sha256(payload(task))):
        raise ValueError('Expected one complete receipt for the registered one-call budget')
    result = receipt['result']
    if (result.get('error') or result['adapter'] != (model != 'base') or
            not 0 < result['input_tokens'] <= 8192 or not 0 <= result['generated_tokens'] == len(result['ids']) <= 512):
        raise ValueError('The recovered completion differs from its expected model or budget')
    return result, receipt


def run(config):
    os.umask(0o077)
    root, out = Path.cwd(), Path(config['run'])
    sys.path.insert(0, str(root/'experiments/039-release-development'))
    from recovery import served_weight_hashes
    from run import effective, reference_protocol

    design = config['design']
    inputs = Path(config['prompts'])
    if sha256(inputs) != design['inputs_sha256'] or sha256(root/'private/stage.json') != config['stage_sha256']:
        raise ValueError('The registered inputs or evaluator changed')
    tasks = json.loads(gzip.decompress(inputs.read_bytes()))
    if [t['slot'] for t in tasks] != list(range(1, len(tasks)+1)):
        raise ValueError('Expected the complete frozen panel in its original order')
    common = reference_protocol(root)
    if common['evaluation_profile_sha256'] != design['evaluation_profile_sha256']:
        raise ValueError('The evaluation profile differs from the registered profile')
    runtime = read(root/'private/parent-runtime.json')
    private = out/'private'
    (private/'claims').mkdir(mode=0o700, parents=True, exist_ok=True)
    history = private/'journals.json'
    journals = read(history) if history.exists() else {m:[] for m in MODELS}
    status = out/'status.json'
    state = {'phase':'loading','checked_pairs':0,'counts':{},'started_utc':utc(),'design_sha256':config['design_sha256'],
             'optimizer_updates':0,'final_test_accesses':0,'weights_public':False}
    if status.is_file():
        previous = read(status)
        if previous['design_sha256'] != config['design_sha256']:
            raise ValueError('Cannot resume a different protocol')
        state['started_utc'] = previous['started_utc']
    atomic_json(status, state)
    telemetry = Telemetry(out/'telemetry.csv', 'native-generations')
    try:
        with single_writer(gpu_lock_path()):
            occupied = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'], text=True)
            if occupied.strip():
                raise RuntimeError('GPU is occupied by another process')
            verify_model(runtime['model'],root/common['model_manifest_path'],read(root/common['evaluation_profile_path']))
            backend = JournalBackend(root,out,runtime,common,[])
            backend.number = max((int(p.name.split('-')[0]) for p in (private/'backends').glob('[0-9][0-9][0-9][0-9]-*') if p.is_dir()),default=0)
            telemetry.start()
            try:
                for model in MODELS:
                    panel = expected_tasks(tasks,model)
                    if len(panel) != design['requests'][model]:
                        raise ValueError('Different task count for this check point')
                    role = 'base' if model=='base' else 'student'
                    if model=='base':
                        backend.protocol = effective(common,'base')
                    else:
                        path = root/f'private/comparison-{model}/function-diagnostic-protocol.json'
                        if sha256(path) != design['comparison_protocol_sha256'][model]:
                            raise ValueError('The restored adapter handoff changed')
                        plan = read(path)
                        files = plan['all_adapter_files_sha256']
                        if any(files[k]!=v for k,v in design['adapter_files_sha256'][model].items()):
                            raise ValueError('The registered adapter differs from the original handoff')
                        backend.protocol = effective(dict(common,adapter_directory=plan['adapter_directory'],
                            all_adapter_files_sha256=files,adapter_sha256=served_weight_hashes(files)),'candidate')
                    socket = None
                    for number,task in enumerate(panel,1):
                        rid = request_identity(key(model,task['slot']),1)
                        previous = [d for d in journals[model] if (private/'backends'/d/'requests'/rid).exists()]
                        if len(previous)>1:
                            raise RuntimeError('Multiple claims for one registered generation')
                        if previous:
                            directory = previous[0]
                        else:
                            if socket is None:
                                state.update(phase='loading',model=model)
                                atomic_json(status,state)
                                socket = backend.ensure(role,time.time()+600)
                                directory = backend.journal_path.parent.name
                                journals[model].append(directory)
                                atomic_json(history,journals)
                            directory = backend.journal_path.parent.name
                            generate_once(socket,backend.journal_path,key(model,task['slot']),1,payload(task),180,180)
                        result,receipt = response_from(out,directory,model,task,design)
                        claim = {'directory':directory,'request_id':rid,'payload_sha256':receipt['payload_sha256'],
                                 'result_sha256':identity_digest(result)}
                        dest = claim_path(out,model,task['slot'])
                        if dest.exists() and read(dest)!=claim:
                            raise ValueError('The original generation claim changed')
                        atomic_json(dest,claim)
                        state['counts'][model]=number
                        state.update(phase='generating',model=model,checked_pairs=sum(state['counts'].values()))
                        atomic_json(status,state)
                    if socket is not None:
                        backend.check_exclusive()
                    backend.stop()
            finally:
                backend.stop()
                state['telemetry']=telemetry.stop()
        if state['counts']!=design['requests']:
            raise ValueError('Account for every registered generation')
        state.update(phase='complete',finished_utc=utc())
        atomic_json(status,state)
    except BaseException as error:
        state.update(phase='failed',error_type=type(error).__name__)
        atomic_json(status,state)
        raise
