"""Recompute the numerical behavior of archived adapters on eight familiar training specifications."""

import csv
from hashlib import sha256
import json
from pathlib import Path


MODELS = ('065', '069', 'e1', 'e2', 'e4')


def load(path):
    return json.loads(path.read_bytes())


def compute(folder):
    data = folder / 'contract-replay.csv'
    meta = load(folder / 'replay-audit.json')
    root = folder.parents[3]
    references = {}
    for key in ('bank', 'epoch_sweep'):
        source = root / meta[key]['path']
        assert sha256(source.read_bytes()).hexdigest() == meta[key]['sha256']
        references[key] = source
    assert meta['optimizer_updates'] == meta['new_model_calls'] == meta['final_test_accesses'] == 0
    bank = {r['slot']: r for r in load(references['bank'])['encoded_bank']}
    with references['epoch_sweep'].open(newline='') as f:
        familiar = {(r['arm'],int(r['slot'])): r for r in csv.DictReader(f) if r['split'] == 'training_fit'}
    with data.open(newline='') as f:
        rows = list(csv.DictReader(f))
    scores = {(r['arm'], int(r['slot'])): r for r in rows}
    assert len(bank) == 8 and len(rows) == len(scores) == meta['verified_request_receipts'] == 40
    assert set(scores) == {(arm, slot) for arm in MODELS for slot in bank}
    assert len({r['source_receipt'] for r in rows}) == 40
    for slot, expected in bank.items():
        hist = scores['069',slot]
        for arm in MODELS:
            r = scores[arm,slot]
            assert r['language'] == expected['language'] and all(r[k] == hist[k] for k in (
                'original_cases', 'extra_cases', 'extra_cases_sha256', 'prompt_prefix_sha256'))
            hashes = ('extra_cases_sha256','prompt_prefix_sha256','source_receipt','program_sha256')
            assert all(len(r[k]) == 64 and all(c in '0123456789abcdef' for c in r[k]) for k in hashes)
            assert 0 < int(r['generated_tokens']) <= 512
            assert int(r['original_cases']) + int(r['extra_cases']) == expected['native_assertions']
            for split in ('original','extra'):
                assert 0 <= int(r[split+'_passed']) <= int(r[split+'_cases'])
            if arm != '069':
                frozen = familiar[arm,slot]
                assert (r['language'],r['original_cases'],r['original_passed'],r['generated_tokens']) == (
                    frozen['language'],frozen['cases'],frozen['passed_cases'],frozen['output_tokens'])
        assert hist['source_receipt'] == expected['source_receipt']
        assert expected['negative_failed_assertions'] == expected['native_assertions'] - int(hist['original_passed']) - int(hist['extra_passed'])
    distinct = len({(r['slot'],r['program_sha256']) for r in rows})
    assert distinct == meta['distinct_programs_executed']
    summary = {}
    for arm in MODELS:
        group = [scores[arm, slot] for slot in bank]
        sums = {k: sum(int(r[k]) for r in group) for k in ('original_passed','original_cases','extra_passed','extra_cases')}
        assert sums['original_cases'] == 161 and sums['extra_cases'] == 623
        both = sum(all(int(r[s+'_passed']) == int(r[s+'_cases']) for s in ('original','extra')) for r in group)
        sums.update(all_cases_passed=sums['original_passed']+sums['extra_passed'], complete_contracts=both,
                    identical_programs_to_065=sum(r['program_sha256'] == scores['065',int(r['slot'])]['program_sha256'] for r in group))
        summary[arm] = sums
    return {'tasks':len(bank),'original_cases':161,'supplemental_cases':623,'cases_per_arm':784,
            'verified_request_receipts':40,'distinct_programs_executed':distinct,'arms':summary,
            'new_model_calls':0,'optimizer_updates':0,'final_test_accesses':0,'weights_public':False}


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    for file in sorted(root.glob('results/*/contract-replay.csv')):
        assert compute(file.parent) == load(file.with_name('summary.json'))
        assert file.with_name('training-contracts.png').is_file()
    print('Verified available training-contract replays.')
