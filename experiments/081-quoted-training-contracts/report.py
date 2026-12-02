"""Recompute paired strict outcomes of two training-prompt renderings."""
import csv
import json
from pathlib import Path


def summarize(rows):
    if len(rows) != len({int(r['original_slot']) for r in rows}) or len(rows) != 31:
        raise ValueError('Require all 31 distinct original training requests')
    old = [r['original_outcome'] == 'pass' for r in rows]
    new = [r['quoted_outcome'] == 'pass' for r in rows]
    if any(int(r['same_tests']) != 1 or int(r['different_prompt_tokens']) != 1 for r in rows):
        raise ValueError('Use the same native suite and genuinely different input encodings')
    return {'paired_tasks':len(rows), 'original_passes':sum(old), 'quoted_passes':sum(new),
            'gains':sum(b and not a for a,b in zip(old,new)), 'losses':sum(a and not b for a,b in zip(old,new)),
            'both_pass':sum(a and b for a,b in zip(old,new)), 'both_fail':sum(not a and not b for a,b in zip(old,new))}


if __name__=='__main__':
    root=Path(__file__).resolve().parent
    rules=json.loads((root/'preregistration.json').read_text())
    assert rules['original_requests']==rules['planned_new_requests']==31
    assert rules['calls_per_request']==1 and rules['max_input_tokens']==8192 and rules['max_output_tokens']==512
    for p in root.glob('results/*/paired.csv'):
        with p.open(newline='') as f:scores=summarize(list(csv.DictReader(f)))
        measured=json.loads((p.parent/'summary.json').read_text())
        assert scores==measured['paired'] and measured['native_replays_of_new_answers']==62
        assert measured['official_final_accesses']==measured['optimizer_updates']==0
    print('Verified the frozen collection budget and available paired measurements.')
