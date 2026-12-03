"""Repeat the original 097 computation with the optimizer and auditor bound to the final protocol."""
import argparse
import importlib.util
import json
import os
from pathlib import Path

from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.common.runstate import atomic_json


EXP = Path('experiments/097-localized-repair-targets')
FIRST = Path('private')/EXP.name
JOB = Path('private')/(EXP.name+'-retry')
RUN = Path('runs/q097-localized-repair-targets-retry')
FINAL = JOB/'protocol.json'
POLICY = EXP/'audit-recovery.json'


def read(path):
    return json.loads(path.read_bytes())


def run(root,phase):
    policy=read(root/POLICY)
    first=FIRST/'protocol.json'
    if sha256(root/first)!=policy['first_registered_protocol_sha256'] or sha256(root/EXP/'train.py')!=policy['original_trainer_sha256']:
        raise ValueError('Restore the exact initial training protocol and implementation')
    spec=importlib.util.spec_from_file_location('original_localized_trainer',root/EXP/'train.py')
    original=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    original.JOB,original.RUN=JOB,RUN
    original.DATA,original.SOURCES,original.BUNDLE,original.SCOPE=(JOB/n for n in
        ('training.json','sources.json','intake.json','verified-source-scope.json'))
    # The original freezer writes an intermediate plan before the retry-specific files are bound.
    provisional=JOB/'input-protocol.json'
    original.PROTOCOL=provisional if phase=='freeze' else FINAL
    load=original.load

    def load_with_final_receipt(path,name):
        shared=load(path,name)
        if path==root/original.SHARED:
            create=shared.workers
            def workers(directory,design):
                encoder,engine=create(directory,design)
                encoder.PROTOCOL=engine.PROTOCOL=FINAL
                return encoder,engine
            shared.workers=workers
        return shared

    original.load=load_with_final_receipt
    if phase=='freeze':
        result=original.run(root,phase)
        old,plan=read(root/first),read(root/provisional)
        fields=('revision','recipe','adapter_path','expected_records','optimizer_updates','epochs','order_sha256','inputs_sha256','labels_sha256')
        if (any(old[k]!=plan[k] for k in fields) or sha256(root/old['data_path'])!=sha256(root/plan['data_path'])
                or set(old['frozen_files']).intersection([str(EXP/'retry.py'),str(POLICY)])):
            raise ValueError('The two attempts must have identical parent, data, order, labels and optimizer inputs')
        pins=(provisional,EXP/'retry.py',POLICY,first)
        plan['frozen_files']={**plan['frozen_files'],**{str(p):sha256(root/p) for p in pins}}
        plan['receipt_recovery']='separate attempt with the final protocol supplied to both training and audit'
        if (root/FINAL).exists():
            if read(root/FINAL)!=plan:
                raise ValueError('The published retry protocol changed')
        else:
            atomic_json(root/FINAL,plan)
        return dict(result,protocol_sha256=sha256(root/FINAL))
    expected=sha256(root/FINAL)
    if phase=='audit' and read(root/RUN/'result.json')['protocol_sha256']!=expected:
        raise ValueError('The optimizer recorded a different protocol from the published retry')
    result=original.run(root,phase)
    actual=read(root/RUN/('integrity.json' if phase=='audit' else 'result.json'))
    if actual['protocol_sha256']!=expected:
        raise ValueError('Both the optimizer and the independent auditor must record the final protocol')
    return result


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=('freeze','train','audit'))
    parser.add_argument('--root',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(run(args.root.resolve(),args.phase),allow_nan=False),flush=True)
