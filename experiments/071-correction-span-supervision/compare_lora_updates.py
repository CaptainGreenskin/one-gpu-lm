"""Measure how two standard PEFT LoRA checkpoints change the same parent, on CPU."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
from safetensors import safe_open


def product_change(base, updated):
    """Low-rank factors of B1 A1 - B0 A0, avoiding cancellation of nearly equal full products."""
    b0,a0=base
    b1,a1=updated
    return np.concatenate((b0,b1-b0),axis=1),np.concatenate((a1-a0,a1),axis=0)


def inner(left,right):
    """Frobenius inner product of two factored matrices."""
    b,a=left
    d,c=right
    return float(np.sum((b.T@d)*(a@c.T),dtype=np.float64))


def checksum(path):
    h=sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):
            h.update(block)
    return h.hexdigest()


def settings(folder):
    cfg=json.loads((folder/'adapter_config.json').read_bytes())
    if cfg['peft_type'].upper()!='LORA' or cfg.get('bias','none')!='none' or any(cfg.get(k) for k in
            ('rank_pattern','alpha_pattern','use_dora','lora_bias','modules_to_save','target_parameters')):
        raise ValueError('Expected standard LoRA weights with a single rank and scale')
    rank=int(cfg['r'])
    if rank<=0:
        raise ValueError('Expected a positive rank')
    scaling=float(cfg['lora_alpha'])/(math.sqrt(rank) if cfg.get('use_rslora') else rank)
    return rank,scaling,bool(cfg.get('fan_in_fan_out')),cfg.get('base_model_name_or_path'),cfg.get('revision')


def compare(parent,whole,span):
    inputs=(parent,whole,span)
    config=settings(parent)
    if any(settings(folder)!=config for folder in inputs[1:]):
        raise ValueError('Base model, orientation, rank and scale must match across the three adapters')
    rank,scale=config[:2]
    if not math.isfinite(scale) or scale<=0:
        raise ValueError('Expected a finite positive scale')
    files=[folder/'adapter_model.safetensors' for folder in inputs]
    total=np.zeros(5,dtype=np.float64)
    params=0;changed=[0,0,0]
    with ExitStack() as context:
        handles=[context.enter_context(safe_open(str(p),framework='np')) for p in files]
        names=set(handles[0].keys())
        if not names or any(set(h.keys())!=names for h in handles[1:]):
            raise ValueError('The three checkpoints must contain the same complete adapter tensor set')
        pairs=[(name,name.replace('.lora_A.','.lora_B.')) for name in sorted(names) if '.lora_A.' in name]
        if len(pairs)*2!=len(names) or {n for pair in pairs for n in pair}!=names:
            raise ValueError('Expected matching linear LoRA A/B tensors for every module')
        for name_a,name_b in pairs:
            factors=[(h.get_tensor(name_b).astype(np.float64),h.get_tensor(name_a).astype(np.float64)) for h in handles]
            b,a=factors[0]
            if b.ndim!=2 or a.ndim!=2 or b.shape[1]!=rank or a.shape[0]!=rank or any(
                    x.shape!=b.shape or y.shape!=a.shape for x,y in factors[1:]):
                raise ValueError('The matrix dimensions differ across matched modules')
            dw,ds,dsw=[product_change(factors[i],factors[j]) for i,j in ((0,1),(0,2),(1,2))]
            values=np.array([inner(factors[0],factors[0]),inner(dw,dw),inner(ds,ds),inner(dw,ds),inner(dsw,dsw)])*scale**2
            if not np.isfinite(values).all() or min(values[0],values[1],values[2],values[4])<0:
                raise ValueError('Nonfinite or invalid effective-update norm')
            total+=values
            params+=a.size+b.size
            for i,k in enumerate((1,2,4)):
                changed[i]+=int(values[k]>0)
    parent_sq,whole_sq,span_sq,cross,distance_sq=map(float,total)
    if not math.isclose(whole_sq+span_sq-2*cross,distance_sq,rel_tol=1e-7,abs_tol=1e-12*max(1.0,whole_sq+span_sq)):
        raise ValueError('The direct inter-arm distance disagrees with the inner-product identity')
    lengths=[math.sqrt(v) for v in (parent_sq,whole_sq,span_sq,distance_sq)]
    cosine=cross/(lengths[1]*lengths[2]) if lengths[1] and lengths[2] else None
    if cosine is not None and abs(cosine)>1+1e-8:
        raise ValueError('Computed an invalid update cosine')
    return {'modules':len(pairs),'tensors':len(names),'lora_parameters':params,'rank':rank,'scaling':scale,
            'parent_adapter_norm':lengths[0],'whole_delta_norm':lengths[1],'span_delta_norm':lengths[2],
            'between_arms_norm':lengths[3],'whole_span_inner_product':cross,'whole_span_cosine':cosine,
            'changed_modules':dict(zip(('whole_vs_parent','span_vs_parent','between_arms'),changed)),
            'adapter_safetensors_sha256':dict(zip(('parent','whole','span'),map(checksum,files)))}


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for role in ('parent','whole','span'):
        cli.add_argument('--'+role,required=True,type=Path)
    args=cli.parse_args()
    print(json.dumps(compare(args.parent,args.whole,args.span),indent=2,allow_nan=False))
