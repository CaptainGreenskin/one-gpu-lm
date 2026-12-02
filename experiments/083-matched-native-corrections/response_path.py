"""Locate a new answer relative to the first differing token in an executable positive/negative pair."""
from itertools import takewhile


def compare(original, target, generated):
    """All three sequences use the same tokenizer, assistant prefix and stop-token convention."""
    if not original or not target:
        raise ValueError('Both training continuations must contain tokens')
    shared = sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1], zip(original, target)))
    if shared == min(len(original), len(target)):
        raise ValueError('Expected distinct continuations with an explicit end token')
    comparable = min(len(generated), shared)
    if list(generated[:comparable]) != list(original[:comparable]):
        branch = 'diverged_before_edit'
    elif len(generated) < shared:
        branch = 'ended_before_edit'
    elif len(generated) == shared:
        branch = 'ended_at_edit'
    elif generated[shared] == target[shared]:
        branch = 'chose_target_token'
    elif generated[shared] == original[shared]:
        branch = 'kept_original_token'
    else:
        branch = 'other_token_at_edit'
    return {'shared_prefix_tokens': shared, 'branch': branch,
            'exact_original_ids': list(generated) == list(original), 'exact_target_ids': list(generated) == list(target)}
