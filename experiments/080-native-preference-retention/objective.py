"""Verified preference pairs with forward KL to the trainable adapter's initial policy."""
from hashlib import sha256


def token_positions(prefix, total, maximum):
    """Causal predictor positions spanning the entire continuation including its EOS."""
    if not 0 < prefix < total or maximum < 2:
        raise ValueError("Expected a nonempty continuation and at least two available positions")
    count = total - prefix
    size = min(count, maximum)
    if size == 1:
        return [prefix - 1]
    return [prefix - 1 + index * (count - 1) // (size - 1) for index in range(size)]


def schedule(rows, width):
    """Every correction is consumed once. Each anchor pool covers every optimizer step."""
    if width < 1 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Invalid batch width or duplicate training ID")
    def order(row):
        return sha256(("native-retention-080-v1/" + row["id"]).encode()).digest()

    groups = {kind: sorted((r["id"] for r in rows if r["kind"] == kind), key=lambda k: order({"id": k}))
              for kind in ("correction", "program", "repository")}
    if sum(map(len, groups.values())) != len(rows) or not all(groups.values()):
        raise ValueError("Expected corrections, verified passing programs, and executed repository anchors")
    pairs = groups["correction"]
    steps = [{"correction": pairs[i:i + width]} for i in range(0, len(pairs), width)]
    for kind in ("program", "repository"):
        pool = groups[kind]
        for i, step in enumerate(steps):
            step[kind] = pool[i::len(steps)] or [pool[i % len(pool)]]
    return steps


def logits_for(model, ids, positions, device):
    import torch
    values = torch.tensor([ids], device=device)
    selected = torch.tensor(positions, device=device)
    output = model(input_ids=values, attention_mask=torch.ones_like(values), logits_to_keep=selected,
                   use_cache=False, return_dict=True).logits
    if output.shape[:2] != (1, len(positions)):
        raise ValueError("The registered network failed to select the requested predictor positions")
    return output[0].float()


def bucket_logp(logits, columns):
    """Log probabilities of each selected token and the combined probability of the others."""
    import torch
    selected = logits.gather(-1, columns)
    tail = logits.scatter(-1, columns, -torch.inf).logsumexp(-1, keepdim=True)
    return torch.cat((selected, tail), dim=-1) - logits.logsumexp(-1, keepdim=True)


def reference_buckets(model, ids, prefix, recipe, device):
    import torch
    positions = token_positions(prefix, len(ids), recipe["anchor_positions"])
    with torch.no_grad():
        logits = logits_for(model, ids, positions, device)
        columns = logits.topk(recipe["top_k"], dim=-1).indices
        logp = bucket_logp(logits, columns)
        if not torch.isfinite(logp).all():
            raise ValueError("Invalid frozen anchor probabilities")
        return positions, columns.cpu(), logp.cpu()


def forward_kl(model, ids, reference, device):
    positions, columns, parent = reference
    current = bucket_logp(logits_for(model, ids, positions, device), columns.to(device))
    parent = parent.to(device)
    return (parent.exp() * (parent - current)).sum(dim=-1).mean()
