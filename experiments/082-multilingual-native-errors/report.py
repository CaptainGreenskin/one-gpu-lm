"""Use the unchanged 079 yield definition on the admitted JS and C++ training modules."""
import csv
import importlib.util
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('native_079_yield',ROOT.parent/'079-native-error-collection'/'report.py')
original=importlib.util.module_from_spec(spec)
spec.loader.exec_module(original)


def check():
    design=json.loads((ROOT/'design.json').read_text())
    assert design['languages']=={'cpp':9,'javascript':8} and design['requests']=={'065':17}
    assert design['verified_native_cases']==137 and design['credits_per_task']==1
    for p in ROOT.glob('results/*/samples.csv'):
        with p.open(newline='') as stream:
            groups=original.summarize(list(csv.DictReader(stream)),design)
        measured=json.loads((p.parent/'summary.json').read_text())
        assert measured['groups']==groups and measured['new_model_calls']==17 and measured['native_replays']==34
        assert measured['optimizer_updates']==measured['official_final_accesses']==0

        if (p.parent / 'integer-cases.json').exists():
            import hashlib
            generator = importlib.util.spec_from_file_location('integer_cases', ROOT / 'integer_cases.py')
            module = importlib.util.module_from_spec(generator)
            generator.loader.exec_module(module)
            bank = module.cases()
            review = json.loads((p.parent / 'integer-cases.json').read_text())
            encoded = json.dumps(bank, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()
            assert hashlib.sha256(encoded).hexdigest() == review['case_bank_sha256']
            assert {k: len(v) for k, v in bank.items()} == review['cases_by_slot']
            assert sum(map(len, bank.values())) == review['distinct_module_inputs']
            with (p.parent / 'integer-cases.csv').open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            assert len(rows) == len(bank) * 3
            for arm, totals in review['arms'].items():
                values = [r for r in rows if r['arm'] == arm]
                assert {r['slot'] for r in values} == set(bank)
                assert all(int(r['cases']) == len(bank[r['slot']]) for r in values)
                assert sum(int(r['passed']) for r in values) == totals['passed_cases']
                assert sum(r['status'] == 'scored' for r in values) == totals['scored_modules']
                assert sum(r['status'] == 'scored' and r['passed'] == r['cases'] for r in values) == totals['whole_modules']
            assert review['new_model_calls'] == review['optimizer_updates'] == review['official_final_accesses'] == 0
            repair = review['reviewed_runtime_correction']
            assert repair['slot'] == 2 and repair['corrected_upstream_assertions'] == 8
            assert repair['original_correct'] == 1 and repair['corrected_correct'] == repair['independent_board_sizes'] == 13
            assert 0 < repair['positive_tokens'] < 512 and 0 < repair['negative_tokens'] < 512
            assert abs(repair['positive_tokens'] - repair['negative_tokens']) * 10 <= repair['negative_tokens']
            assert repair['deterministic_executions_per_suite'] == 2 and repair['optimizer_updates'] == repair['official_final_accesses'] == 0


if __name__=='__main__':
    check()
    print('Verified the multilingual training collection and available measured yields.')
