"""Deterministically enroll topic-disjoint panels and build the native-module requests."""
from hashlib import sha256


LANGUAGES = ('cpp', 'javascript', 'python')
MODELS = ('065', 'base', '072')


def rank(group, value):
    return sha256(f'073-native-modules-v1/{group}/{value}'.encode()).hexdigest()


def balanced_panel(modules, per_language, group):
    by_language = {lang: sorted((r for r in modules if r['language'] == lang),
                                key=lambda r: rank(group, r['id'])) for lang in LANGUAGES}
    if len({(r['language'], r['exercise']) for r in modules}) != len(modules):
        raise ValueError('Each language and upstream exercise must identify one module')

    # One topic can go to one language only. Reassign an earlier slot if needed.
    def fill(slot, visited, owners):
        language, _ = slot
        for row in by_language[language]:
            topic = row['exercise']
            if topic in visited:
                continue
            visited.add(topic)
            previous = owners.get(topic)
            if previous is None or fill(previous[0], visited, owners):
                owners[topic] = (slot, row)
                return True
        return False

    for quota in range(per_language, 0, -1):
        slots = [(lang, i) for i in range(quota) for lang in LANGUAGES]
        owners = {}
        if all(fill(slot, set(), owners) for slot in slots):
            return sorted((entry[1] for entry in owners.values()), key=lambda r: rank(group+'/order',r['id']))
    raise ValueError('No topic-disjoint comparison covers all three languages')


def payload(task):
    return {'operation':'generate', 'messages':[{'role':'user','content':task['prompt']}],
            'max_input_tokens':8192, 'max_new_tokens':512}


def inspect_outcome(result, expected_tests):
    if expected_tests < 3:
        raise ValueError('Expected a native reference with at least three executed tests')
    passed, failed, skipped = (result[key] for key in ('passed','failed','skipped'))
    if min(passed, failed, skipped) < 0 or passed + failed + skipped != result['tests']:
        raise ValueError('Inconsistent native test counts')
    complete_suite = result['reason'] == 'completed' and result['tests'] == expected_tests and skipped == 0
    if complete_suite:
        return 'passed' if passed == expected_tests else 'partial' if passed else 'wrong_answer'
    return 'incomplete_suite' if result['reason'] == 'completed' else result['reason']
