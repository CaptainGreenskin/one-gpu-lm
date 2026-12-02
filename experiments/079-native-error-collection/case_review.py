"""Reproduce the training-label audit from anonymous case and program measurements."""
import ast
from collections import Counter, defaultdict
import csv
from itertools import combinations
import json
from math import comb, isfinite
from pathlib import Path


def numeric_values_equal(left, right):
    if type(left) in (int, float) and type(right) in (int, float):
        return isfinite(left) and isfinite(right) and left == right
    if type(left) is type(right) and isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(numeric_values_equal(a, b) for a, b in zip(left, right))
    return False


def optimal_subsequence(a, b, answer):
    if not (isinstance(answer, tuple) and len(answer) == 2 and type(answer[0]) is int and isinstance(answer[1], str)):
        return False
    size, value = answer
    for text in (a, b):
        it = iter(text)
        if not all(c in it for c in value):
            return False
    previous = [0] * (len(b) + 1)
    for x in a:
        row = [0]
        for j, y in enumerate(b, 1):
            row.append(previous[j-1] + 1 if x == y else max(previous[j], row[-1]))
        previous = row
    return size == len(value) == previous[-1]


def optimal_divisible_subset(values, answer):
    if len(values) > 12:
        raise ValueError('The exhaustive check supports up to 12 input elements')
    if not isinstance(answer, (list, tuple)) or Counter(answer) - Counter(values):
        return False

    def divides(a, b):
        return b == 0 if a == 0 else b % a == 0

    def valid(items):
        return all(divides(a, b) or divides(b, a) for a, b in combinations(items, 2))

    # Every subset of a valid set is valid. One larger cardinality suffices.
    return valid(answer) and not any(valid(s) for s in combinations(values, len(answer) + 1))


def semantic_check(slot, mismatch):
    kind = mismatch['kind']
    if kind == 'exception_terminal_period_only':
        return kind
    if kind == 'unexpected_exception' or kind.endswith('message') or 'exception' in kind:
        return 'strict_failure_without_equivalence_evidence'
    try:
        expected = ast.literal_eval(mismatch['expected'])
        actual = ast.literal_eval(mismatch['actual'])
    except (ValueError, SyntaxError):
        return 'strict_failure_without_equivalence_evidence'
    if numeric_values_equal(expected, actual):
        return 'equal_numeric_values_different_display'
    if slot not in (19, 23, 86):
        return 'strict_failure_without_equivalence_evidence'
    call = ast.parse(mismatch['call'].strip(), mode='eval').body
    args = [ast.literal_eval(a) for a in call.args]
    if slot == 23 and all(optimal_subsequence(*args, a) for a in (expected, actual)):
        return 'different_valid_optimal_subsequences'
    if slot == 86 and all(optimal_divisible_subset(*args, a) for a in (expected, actual)):
        return 'different_valid_optimal_subsets'
    if slot == 19 and len(args) == 2 and all(type(n) is int and n >= 0 for n in args):
        oracle = comb(*args)
        if actual == oracle and expected != oracle:
            return 'candidate_matches_standard_binomial'
    return 'strict_failure_without_equivalence_evidence'


def quoted_exception(call, type_and_message):
    name, separator, message = type_and_message.partition(': ')
    if not separator or not name.isidentifier():
        raise ValueError('Supply a single exception name and message')
    return f' For {call} raise {name} with the exact message {json.dumps(message, ensure_ascii=False)}.'


REVIEW = {
    'exception_terminal_period_only', 'equal_numeric_values_different_display',
    'different_valid_optimal_subsequences', 'different_valid_optimal_subsets',
    'candidate_matches_standard_binomial', 'fixture_import_resolves_failure',
    'candidate_matches_rounded_exact_integer',
}


def summarize(programs, cases, integers, namespace):
    by_slot = defaultdict(list)
    if len({(r['slot'], r['case']) for r in cases}) != len(cases):
        raise ValueError('Each failed test must have one explanation')
    for row in cases:
        by_slot[int(row['slot'])].append(row)
    if len(programs) != len({int(r['slot']) for r in programs}) or set(by_slot) != {int(r['slot']) for r in programs}:
        raise ValueError('Account for every training pair')
    languages = Counter(r['language'] for r in programs)
    quarantine, mixed = [], []
    python_cases = 0
    for p in programs:
        slot = int(p['slot'])
        items = by_slot[slot]
        if len(items) != int(p['discrepancies']):
            raise ValueError('Inconsistent number of discrepancies')
        if p['language'] == 'python':
            python_cases += int(p['completed_cases'])
        matched = sum(item['review'] in REVIEW for item in items)
        if matched == len(items):
            quarantine.append(slot)
        elif matched:
            mixed.append(slot)
    floating = [row for row in integers if int(row['matches_fixture']) == 0]
    namespace_counts = {(r['arm'], int(r['fixture_binds_math'])): int(r['failed']) for r in namespace}
    if set(namespace_counts) != {(a, b) for a in ('candidate', 'source') for b in (0, 1)}:
        raise ValueError('Supply all four independent namespace executions')
    return {'pairs':len(programs), 'languages':dict(languages), 'python_cases':python_cases,
            'python_strict_failed_cases':sum(r['language'] == 'python' for r in cases),
            'python_strict_failure_kinds':dict(Counter(r['strict_kind'] for r in cases if r['language'] == 'python')),
            'review_by_case':dict(Counter(r['review'] for r in cases)),
            'pairs_with_all_discrepancies_flagged':sorted(quarantine), 'pairs_with_some_discrepancies_flagged':sorted(mixed),
            'js_assertions_checked':len(integers), 'js_literal_mismatches':len(floating),
            'js_mismatches_where_candidate_matches_exact_rounding':sum(int(r['candidate_correctly_rounded']) for r in floating),
            'fixture_namespace_counts':{a:[namespace_counts[a,b] for b in (0,1)] for a in ('candidate','source')}}


def check(folder):
    def rows(name):
        with (folder / name).open(newline='') as stream:
            return list(csv.DictReader(stream))
    actual = summarize(rows('programs.csv'), rows('discrepancies.csv'), rows('integer-rounding.csv'), rows('fixture-namespace.csv'))
    expected = json.loads((folder/'summary.json').read_text())
    if actual != expected['observations'] or expected['official_final_accesses'] or expected['new_model_calls']:
        raise ValueError('Public measurements differ from the recorded audit')
    return actual


if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    for result in sorted(root.glob('results/*/discrepancies.csv')):
        findings = check(result.parent)
        print(f"Reconciled {findings['pairs']} training pairs and {findings['python_cases']} Python examples.")
