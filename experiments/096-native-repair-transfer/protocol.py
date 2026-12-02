"""Construct one extra attempt from the student's own prior code and summarize native outcomes."""
from collections import Counter
from hashlib import sha256


def feedback_first(module):
    return sha256(('096-pair-order/v1/'+str(module)).encode()).digest()[0] % 2 == 0


def repair_prompt(statement, previous, diagnostic, suffix):
    if not previous.strip() or not statement.strip():
        raise ValueError('Expected a module statement and the code actually returned by the student')
    parts = [statement, 'Your previous implementation failed the original module tests.', 'Previous implementation:\n'+previous]
    if diagnostic is not None:
        if not 0 < len(diagnostic) <= 550:
            raise ValueError('Expected one bounded observation')
        parts.append('One observed test failure:\n'+diagnostic)
    parts.append('Inspect your previous implementation and return a corrected complete implementation.')
    return '\n\n'.join(parts)+suffix


def passed(row):
    return row['ended'] and row['replay_agrees'] and row['upstream']=='pass' and row['extra']=='pass'


def eligible(row):
    return bool(row['arm']=='baseline' and not row['reserved'] and row['ended'] and row['replay_agrees']
                and row['upstream']=='test_failure' and row['diagnostic_kind'])


def tally(baseline, pairs):
    if len({r['module'] for r in baseline}) != len(baseline):
        raise ValueError('Duplicate first answer for one module')
    candidates = {r['module'] for r in baseline if eligible(r)}
    by={(r['module'],r['arm']):r for r in pairs}
    if len(by)!=len(pairs) or set(by)!={(m,a) for m in candidates for a in ('review','feedback')}:
        raise ValueError('Expected both additional attempts for every eligible original failure')
    successes={a:{m for m in candidates if passed(by[m,a])} for a in ('review','feedback')}
    return {'baseline':len(baseline),'fully_passed_first_try':sum(map(passed,baseline)),
            'first_try_upstream_passed':sum(r['upstream']=='pass' and r['replay_agrees'] and r['ended'] for r in baseline),
            'reserved':sum(r['reserved'] for r in baseline),'reserved_passed':sum(r['reserved'] and passed(r) for r in baseline),
            'eligible_actual_errors':len(candidates),'new_repair_calls':len(by),
            'review_passed':len(successes['review']),'feedback_passed':len(successes['feedback']),
            'both_passed':len(successes['review'] & successes['feedback']),
            'feedback_only':len(successes['feedback'] - successes['review']),
            'review_only':len(successes['review'] - successes['feedback']),
            'neither':len(candidates - successes['feedback'] - successes['review']),
            'unique_verified_repairs':len(successes['review'] | successes['feedback']),
            'eligible_by_language':dict(Counter(r['language'] for r in baseline if eligible(r)))}
