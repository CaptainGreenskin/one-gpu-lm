"""Recompute the paired code-edit table from anonymous native results and equality flags."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path


STATES = ('unchanged', 'edited_failed', 'passed')


def read_csv(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def compare(grades, edits):
    scores = {(int(r['slot']), r['arm']): r for r in grades}
    if len(scores) != len(grades):
        raise ValueError('Duplicate native score')
    observed = {}
    for row in edits:
        key = (int(row['slot']), row['arm'])
        if key not in scores or key in observed or row['code_changed'] not in {'0', '1'}:
            raise ValueError('Unexpected or duplicate equality flag')
        passed = scores[key]['outcome'] == 'passed'
        changed = row['code_changed'] == '1'
        if passed and not changed:
            raise ValueError('The identical failed program cannot count as repaired')
        observed[key] = 'passed' if passed else 'edited_failed' if changed else 'unchanged'
    slots = sorted({slot for slot, _ in scores})
    if set(scores) != set(observed) or set(scores) != {(slot, arm) for slot in slots for arm in ('review', 'feedback')}:
        raise ValueError('Both arms need the same scored tasks and equality flags')
    counts = Counter((observed[slot, 'review'], observed[slot, 'feedback']) for slot in slots)
    return {
        'paired_training_modules': len(slots),
        'matrix_review_to_feedback': {a: {b: counts[a, b] for b in STATES} for a in STATES},
        'per_arm': {arm: {status: sum(observed[slot, arm] == status for slot in slots) for status in STATES}
                    for arm in ('review', 'feedback')},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('native_grades', type=Path)
    parser.add_argument('edits', type=Path)
    parser.add_argument('--check', type=Path, help='Compare with a saved summary')
    args = parser.parse_args()
    result = compare(read_csv(args.native_grades), read_csv(args.edits))
    if args.check and result != json.loads(args.check.read_bytes()):
        raise ValueError('Edit table differs from the saved result')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
