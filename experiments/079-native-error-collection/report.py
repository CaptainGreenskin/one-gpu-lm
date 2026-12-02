"""Recompute training-source collection counts using only the anonymous public measurements."""
from collections import Counter
import csv
import json
from math import isfinite
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUTCOMES = ('pass', 'test_failure', 'execution_failure', 'empty', 'coverage_mismatch')


def flag(x):
    if str(x) not in ('True', 'False'):
        raise ValueError('Invalid recorded boolean')
    return str(x) == 'True'


def summarize(rows, design):
    if len(rows) != design['requests']['065'] or {int(r['slot']) for r in rows} != set(range(1, len(rows) + 1)):
        raise ValueError('Supply the complete one-call panel')
    if dict(Counter(r['language'] for r in rows)) != design['languages']:
        raise ValueError('Language counts differ from the registered collection')
    if sum(int(r['native_cases']) for r in rows) != design['verified_native_cases']:
        raise ValueError('Reference suite coverage does not match')
    groups = {}
    for language in [*sorted(design['languages']), 'all']:
        chosen = [r for r in rows if language == 'all' or r['language'] == language]
        outcomes = dict.fromkeys(OUTCOMES, 0)
        kept = corrections = unstable = 0
        for r in chosen:
            n, secs = int(r['output_tokens']), float(r['generation_seconds'])
            if (r['outcome'] not in outcomes or not 0 <= n <= 512 or not 0 < int(r['input_tokens']) <= 8192
                    or not isfinite(secs) or secs <= 0 or int(r['native_cases']) < 3):
                raise ValueError('Invalid budget, native result or timing')
            same = flag(r['replay_agrees'])
            ended = flag(r['candidate_ended_within_budget'])
            if ended and (flag(r['hit_output_limit']) or n == 0):
                raise ValueError('Invalid completion boundary')
            outcomes[r['outcome']] += 1
            unstable += not same
            kept += bool(same and ended and r['outcome'] == 'pass')
            corrections += bool(same and ended and r['outcome'] == 'test_failure')
        groups[language] = {'tasks': len(chosen), 'outcomes': outcomes, 'unstable_native_replay': unstable,
                            'verified_parent_successes': kept, 'observed_test_failures_with_reference': corrections,
                            'at_output_limit': sum(flag(r['hit_output_limit']) for r in chosen)}
    return groups


if __name__ == '__main__':
    design = json.loads((ROOT/'design.json').read_text())
    assert design['credits_per_task'] == 1 and design['requests'] == {'065': sum(design['languages'].values())}
    assert design['max_input_tokens'] == 8192 and design['max_output_tokens'] == 512
    assert design['official_final_accesses'] == design['optimizer_updates'] == 0
    for file in ROOT.glob('results/*/samples.csv'):
        with file.open(newline='') as stream:
            groups = summarize(list(csv.DictReader(stream)), design)
        result = json.loads((file.parent/'summary.json').read_text())
        assert groups == result['groups'] and result['model_calls'] == design['requests']['065']
        assert result['native_replays_of_generated_programs'] == 2 * result['model_calls']
        assert result['optimizer_updates'] == result['official_final_accesses'] == 0
    for path in ROOT.glob('results/*/multilingual-intake.json'):
        summary = json.loads(path.read_text())
        with (path.parent / 'multilingual-intake.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        assert len({(r['source'], r['slot']) for r in rows}) == len(rows) == summary['distinct_prompts']
        assert {k: sum(r['language'] == k for r in rows) for k in summary['languages']} == summary['languages']
        assert sum(int(r['native_checks']) for r in rows) == summary['native_checks']
        assert sum(int(r['additional_checks']) for r in rows) == summary['additional_checks']
        assert all(0 < int(r['positive_tokens']) < 512 and 0 < int(r['negative_tokens']) < 512 for r in rows)
        assert all(10 * abs(int(r['positive_tokens']) - int(r['negative_tokens'])) <= int(r['negative_tokens']) for r in rows)
        assert summary['cpp_failures_reviewed'] == 2 and summary['cpp_error_families'] == 1
        assert summary['optimizer_updates'] == summary['official_final_accesses'] == summary['new_model_calls'] == 0
    print('Verified the registered training-source budget and available measured yields.')
