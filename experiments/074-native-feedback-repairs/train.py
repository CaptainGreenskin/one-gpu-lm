"""Train the verified 074 native preference pairs with the previously measured DPO trainer."""
from argparse import ArgumentParser
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path


EXPERIMENT=Path('experiments/074-native-feedback-repairs')
PARENT=Path('experiments/065-observed-function-dpo')
DRIVER=Path('experiments/067-on-policy-function-corrections/train.py')
RUN=Path('runs/q074-native-feedback-dpo')


def main(root, phase):
    recipe=json.loads((root/EXPERIMENT/'recipe.json').read_bytes())
    if (sha256((root/DRIVER).read_bytes()).hexdigest()!=recipe['continuation_driver_sha256'] or
            sha256((root/PARENT/'train.py').read_bytes()).hexdigest()!=recipe['published_trainer_sha256']):
        raise ValueError('The registered continuation or DPO implementation changed')
    spec=importlib.util.spec_from_file_location('audited_native_dpo_continuation',root/DRIVER)
    driver=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(driver)
    driver.EXPERIMENT,driver.PARENT,driver.JOB,driver.RUN=EXPERIMENT,PARENT,Path('private')/EXPERIMENT.name,RUN
    return driver.main(root,phase)


if __name__=='__main__':
    os.umask(0o077)
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('phase',choices=('freeze','train','audit'))
    cli.add_argument('--root',type=Path,required=True)
    args=cli.parse_args()
    print(json.dumps(main(args.root.resolve(),args.phase),allow_nan=False),flush=True)
