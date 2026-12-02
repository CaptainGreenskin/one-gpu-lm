"""Compare the effective linear-weight changes of two vanilla LoRAs trained from one parent."""
import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path


def inner(first, second):
    """Frobenius inner product of low-rank products, calculated in rank space."""
    import numpy as np
    return math.fsum(float(np.sum((b.T @ d) * (a @ c.T), dtype=np.float64))
                     for b, a in first for d, c in second)


def difference(child, parent):
    b, a = child
    original_b, original_a = parent
    return [(b - original_b, a), (original_b, a - original_a)]


def measurements(parent, first, second):
    left = difference(first, parent)
    right = difference(second, parent)
    between = difference(first, second)
    p = [parent]
    return {
        'parent_sq': inner(p, p),
        'left_sq': inner(left, left),
        'right_sq': inner(right, right),
        'between_sq': inner(between, between),
        'left_right': inner(left, right),
        'parent_left': inner(p, left),
        'parent_right': inner(p, right),
    }


def summary(values):
    if not all(math.isfinite(x) for x in values.values()):
        raise ValueError('Nonfinite adapter statistics')
    p, a, b, diff = (max(0.0, values[k]) for k in ('parent_sq', 'left_sq', 'right_sq', 'between_sq'))
    cross = values['left_right']
    if not math.isclose(diff, a + b - 2*cross, rel_tol=1e-6, abs_tol=1e-10*(1+a+b)):
        raise ValueError('The direct difference disagrees with the two measured update directions')
    def cosine(dot, x, y):
        if x == 0 or y == 0:
            return None
        value = dot / math.sqrt(x*y)
        if abs(value) > 1 + 1e-8:
            raise ValueError('Invalid projection cosine')
        return max(-1.0, min(1.0, value))
    return {
        'parent_norm': math.sqrt(p), 'left_change_norm': math.sqrt(a),
        'right_change_norm': math.sqrt(b), 'between_norm': math.sqrt(diff),
        'left_change_over_parent': math.sqrt(a/p) if p else None,
        'right_change_over_parent': math.sqrt(b/p) if p else None,
        'change_cosine': cosine(cross, a, b),
        'left_cosine_with_parent': cosine(values['parent_left'], p, a),
        'right_cosine_with_parent': cosine(values['parent_right'], p, b),
    }


def config(folder):
    d = json.loads((folder / 'adapter_config.json').read_bytes())
    unsupported = ('use_dora', 'use_rslora', 'rank_pattern', 'alpha_pattern', 'modules_to_save',
                   'fan_in_fan_out', 'lora_bias', 'use_qalora', 'target_parameters')
    if d['peft_type'] != 'LORA' or d.get('bias', 'none') != 'none' or any(d.get(k) for k in unsupported):
        raise ValueError('This calculation requires vanilla linear LoRA with one uniform rank and scale')
    if type(d['r']) is not int or d['r'] <= 0 or not math.isfinite(d['lora_alpha']):
        raise ValueError('Invalid adapter rank or scale')
    return d


def compare(parent_dir, first_dir, second_dir):
    import numpy as np
    from safetensors import safe_open
    folders = (parent_dir, first_dir, second_dir)
    configs = [config(folder) for folder in folders]
    identity = {(d.get('base_model_name_or_path'), d.get('revision'), d['r']) for d in configs}
    if len(identity) != 1:
        raise ValueError('Require matched base-model identity, revision and LoRA rank')
    rank = configs[0]['r']
    scale = [d['lora_alpha'] / rank for d in configs]
    suffix_a, suffix_b = '.lora_A.weight', '.lora_B.weight'
    with ExitStack() as stack:
        handles = [stack.enter_context(safe_open(str(p/'adapter_model.safetensors'), framework='numpy'))
                   for p in folders]
        keys = set(handles[0].keys())
        modules = sorted(k[:-len(suffix_a)] for k in keys if k.endswith(suffix_a))
        if (not modules or keys != {m+s for m in modules for s in (suffix_a,suffix_b)}
                or any(set(h.keys()) != keys for h in handles[1:])):
            raise ValueError('The three checkpoints must cover the same complete linear A/B factor pairs')
        rows = []
        for name in modules:
            factors = []
            for h, s in zip(handles, scale):
                a = np.asarray(h.get_tensor(name+suffix_a), dtype=np.float64)
                b = np.asarray(h.get_tensor(name+suffix_b), dtype=np.float64) * s
                if (a.ndim != 2 or b.ndim != 2 or a.shape[0] != rank or b.shape[1] != rank
                        or not np.isfinite(a).all() or not np.isfinite(b).all()):
                    raise ValueError('Expected finite, compatible two-dimensional LoRA factors')
                factors.append((b, a))
            if any(b.shape != factors[0][0].shape or a.shape != factors[0][1].shape for b,a in factors):
                raise ValueError('LoRA module shape mismatch')
            rows.append({'module':name, 'products':measurements(*factors)})
    combined = {k:math.fsum(row['products'][k] for row in rows) for k in rows[0]['products']}
    return {'rank':rank,'modules':len(rows),'scale':scale,'combined':summary(combined),
            'per_module':[{'module':r['module'],**summary(r['products'])} for r in rows]}


def self_test():
    import numpy as np
    rng = np.random.default_rng(817)
    b, a = rng.normal(size=(9,3)), rng.normal(size=(3,7))
    base = (b, a)
    up = (b+rng.normal(size=b.shape)*.002, a+rng.normal(size=a.shape)*.004)
    down = (b+rng.normal(size=b.shape)*.003, a-rng.normal(size=a.shape)*.005)
    for left, right in ((up,down),(up,up),(base,down),(base,base)):
        found = measurements(base, left, right)
        p = b@a
        l = left[0]@left[1]-p
        r = right[0]@right[1]-p
        expected = dict(parent_sq=np.vdot(p,p),left_sq=np.vdot(l,l),right_sq=np.vdot(r,r),
                        between_sq=np.vdot(l-r,l-r),left_right=np.vdot(l,r),
                        parent_left=np.vdot(p,l),parent_right=np.vdot(p,r))
        if not all(math.isclose(found[k],float(v),abs_tol=1e-12,rel_tol=1e-10) for k,v in expected.items()):
            raise ValueError('Rank-space products disagree with the explicit dense matrices')
        summary(found)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directories', type=Path, nargs='*', help='Parent adapter, first child, second child')
    parser.add_argument('--self-test', action='store_true', help='Compare rank-space results with explicit tiny dense matrices')
    options = parser.parse_args()
    if options.self_test:
        self_test()
    elif len(options.directories) == 3:
        print(json.dumps(compare(*options.directories), ensure_ascii=False, allow_nan=False, indent=2))
    else:
        parser.error('Pass three adapter directories or --self-test')
