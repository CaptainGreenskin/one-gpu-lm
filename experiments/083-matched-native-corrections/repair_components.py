"""Enumerate observed edits between a wrong program and its tested correction."""
from difflib import SequenceMatcher
from itertools import combinations


def variants(original, corrected, max_changes=6):
    """Yield (changed blocks, total blocks, source) in increasing subset size."""
    before = original.splitlines(keepends=True)
    after = corrected.splitlines(keepends=True)
    ops = SequenceMatcher(None, before, after, autojunk=False).get_opcodes()
    boundaries = [i for i, op in enumerate(ops) if op[0] != 'equal']
    if not 1 <= len(boundaries) <= max_changes:
        raise ValueError('Number of changed blocks outside the exhaustive replay limit')
    names = {i: n for n, i in enumerate(boundaries, 1)}
    for size in range(len(boundaries) + 1):
        for selected in combinations(range(1, len(boundaries) + 1), size):
            parts = []
            for i, (_, a, b, c, d) in enumerate(ops):
                parts.extend(after[c:d] if names.get(i) in selected else before[a:b])
            source = ''.join(parts)
            if (not selected and source != original) or (size == len(boundaries) and source != corrected):
                raise ValueError('The endpoint programs must round-trip exactly')
            yield selected, len(boundaries), source
