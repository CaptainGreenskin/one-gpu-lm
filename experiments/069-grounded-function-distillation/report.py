"""Check the 069 data and evaluation registration without a GPU."""

import json
from hashlib import sha256
from pathlib import Path

from prompts import grounded_prompt


ROOT=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def registration():
    d=read(ROOT/'collection-design.json')
    assert d['distinct_contracts']==d['training_functions']==sum(d['languages'].values())
    assert sum(d['original_failure_types'].values())==d['distinct_contracts']
    assert d['native_assertions']==d['original_cases']+d['hidden_additional_training_probes']
    assert d['optimizer_updates']==d['final_test_accesses']==0 and not d['weights_public']
    assert sha256((ROOT/'prompts.py').read_bytes()).hexdigest()==d['prompt_builder_sha256']
    prompt=grounded_prompt('Native interface',{'input':[1],'expected':9},{'returned':2})
    assert 'Native interface' in prompt and '"expected":9' in prompt and '"returned":2' in prompt
    return d


if __name__=='__main__':
    registration()
    print('Verified the grounded function collection contract.')
