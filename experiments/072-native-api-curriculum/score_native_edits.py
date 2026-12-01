"""Score a reference token and a tested alternative under the same causal prefix."""
from hashlib import sha256
import math

from one_gpu_lm.common.agent_policy import validate_policy
from one_gpu_lm.common.runstate import identity_digest
from one_gpu_lm.common.training_encoding import encode_training_example


def first_choice(reference, alternative, prompt_tokens):
    if not 0 < prompt_tokens < min(len(reference), len(alternative)):
        raise ValueError('Both answers must extend a nonempty prompt')
    if reference[:prompt_tokens] != alternative[:prompt_tokens]:
        raise ValueError('The two answers must use the identical prompt')
    for i in range(prompt_tokens, min(len(reference), len(alternative))):
        if reference[i] != alternative[i]:
            return reference[:i], reference[i], alternative[i]
    raise ValueError('Expected a differing token in the two EOS-terminated answers')


def encode_choice(pair, tokenizer, profile):
    training = dict(profile.get('training', {}), dialogue_format=validate_policy()['format'])
    options = dict(profile, training=training)
    answers = []
    for key, expected in [('chosen', 'target_sha256'), ('rejected', 'rejected_sha256')]:
        if sha256(pair[key].encode()).hexdigest() != pair[expected]:
            raise ValueError('Expected the same program bytes as the native test receipt')
        answers.append(encode_training_example(
            {'messages': pair['messages'], 'target': pair[key]}, tokenizer, options))
    correct, changed = answers
    if (correct['prefix_tokens'] != changed['prefix_tokens']
            or identity_digest(correct['labels']) != pair['target_labels_sha256']
            or not 0 < correct['supervised_tokens'] <= 512
            or any(answer['ids'][-1] != tokenizer.eos_token_id for answer in answers)):
        raise ValueError('The reference must match the actual supervised labels and serving prefix')
    return first_choice(correct['ids'], changed['ids'], correct['prefix_tokens'])


def next_token_margin(model, prefix, correct_id, changed_id, device):
    import torch

    tokens = torch.tensor([prefix], dtype=torch.long, device=device)
    positions = torch.tensor([len(prefix) - 1], dtype=torch.long, device=device)
    logits = model(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                   logits_to_keep=positions, use_cache=False, return_dict=True).logits
    if logits.ndim != 3 or tuple(logits.shape[:2]) != (1, 1):
        raise ValueError('Expected exactly one vocabulary prediction')
    values = logits[0, 0, [correct_id, changed_id]].float()
    margin = float((values[0] - values[1]).item())
    if not math.isfinite(margin):
        raise ValueError('Expected a finite log odds')
    return margin
