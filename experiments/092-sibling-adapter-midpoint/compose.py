"""Compose the two registered rank-eight adapters without loading the base model."""
import argparse
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from one_gpu_lm.common.receipts import sha256
from one_gpu_lm.models.adapter_bundle import FILES, verify_adapter


def require(condition, message):
    if not condition:
        raise ValueError(message)


def project(ba, aa, bb, ab, rank):
    left = np.concatenate((ba, bb), axis=1) / np.sqrt(2.)
    right = np.concatenate((aa.T, ab.T), axis=1) / np.sqrt(2.)
    ql, rl = np.linalg.qr(left, mode='reduced')
    qr, rr = np.linalg.qr(right, mode='reduced')
    core = rl @ rr.T
    u, singular, vt = np.linalg.svd(core, full_matrices=False)
    strength = np.sqrt(singular[:rank])
    b = (ql @ u[:, :rank]) * strength
    a = (strength[:, None] * vt[:rank]) @ qr.T
    pivots = np.argmax(np.abs(b), axis=0)
    signs = np.where(b[pivots, np.arange(rank)] < 0., -1., 1.)
    b = (b * signs).astype(np.float32)
    a = (a * signs[:, None]).astype(np.float32)
    gap = 2. * (rl[:, :rank] @ rr[:, :rank].T - rl[:, rank:] @ rr[:, rank:].T)
    return b, a, np.linalg.norm(singular[rank:]), np.linalg.norm(core), np.linalg.norm(gap)


def read_pair(model, name):
    return tuple(model.get_tensor(name + '.lora_' + s + '.weight').astype(np.float64) for s in ('B', 'A'))


def measure(left, right, candidate, report):
    norms = {'mid': 0., 'gap': 0., 'tail': 0., 'stored': 0.}
    modules = sorted(name.removesuffix('.lora_A.weight') for name in left.keys() if name.endswith('.lora_A.weight'))
    require(set(left.keys()) == set(right.keys()) and len(modules) == 496, 'Match every target module')
    tensors = {}
    per_module = {}
    for module in modules:
        bl, al = read_pair(left, module)
        br, ar = read_pair(right, module)
        b, a, tail, mid, gap = project(bl, al, br, ar, 8)
        tensors[module + '.lora_A.weight'] = np.ascontiguousarray(a)
        tensors[module + '.lora_B.weight'] = np.ascontiguousarray(b)
        per_module[module] = [float(x) for x in (tail, mid, gap)]
        for key, n in (('mid', mid), ('gap', gap), ('tail', tail)):
            norms[key] += float(n * n)
    save_file(tensors, candidate, metadata={'format': 'pt'})
    del tensors
    # A second QR on the reloaded three products measures the actual error without a dense base model.
    with safe_open(candidate, framework='np', device='cpu') as stored:
        for module in modules:
            bl, al = read_pair(left, module)
            br, ar = read_pair(right, module)
            b, a = read_pair(stored, module)
            rb = np.linalg.qr(np.column_stack((.5 * bl, .5 * br, -b)), mode='r')
            ra = np.linalg.qr(np.column_stack((al.T, ar.T, a.T)), mode='r')
            error = float(np.linalg.norm(rb @ ra.T))
            tail, mid, _ = per_module[module]
            require(abs(error - tail) <= 2e-6 * max(mid, 1e-20), 'Reopened factors must match the predicted rank loss')
            per_module[module].append(error)
            norms['stored'] += error**2
    require(norms['mid'] > 0. and norms['gap'] > 0., 'Require two distinct nonzero parent updates')
    with report.open('x') as out:
        json.dump(per_module, out, sort_keys=True)
    return {'modules': len(modules), 'rank': 8, 'endpoint_gap_over_midpoint_norm': (norms['gap']/norms['mid'])**.5,
            'optimal_rank_loss_over_midpoint_norm': (norms['tail']/norms['mid'])**.5,
            'stored_f32_error_over_midpoint_norm': (norms['stored']/norms['mid'])**.5,
            'stored_f32_error_over_half_endpoint_gap': 2*(norms['stored']/norms['gap'])**.5,
            'per_module_norm_columns': ['discarded_singular_values_l2', 'midpoint_frobenius', 'endpoint_gap_frobenius', 'stored_error_frobenius'],
            'per_module_norm_scope': 'Unscaled B@A. Common LoRA multiplier cancels in every ratio.',
            'per_module_sha256': sha256(report)}

def compose(left, right, dest, design):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError('Choose a fresh output directory')
    left_hashes,right_hashes=(parent['adapter_files_sha256'] for parent in design['parents'])
    config=json.loads((left/FILES[0]).read_bytes())
    require((left/FILES[0]).read_bytes()==(right/FILES[0]).read_bytes() and config['r']==8 and config['lora_alpha']==16
            and config['bias']=='none' and not any(config.get(k) for k in
            ('rank_pattern','alpha_pattern','use_dora','use_rslora','fan_in_fan_out','modules_to_save')),
            'Require the registered matching plain LoRA factors and common scale')
    profile={'model_id':design['model_id'],'revision':design['revision'],
             'lora':{k:config[k] for k in ('r','lora_alpha','lora_dropout','target_modules')}}
    for path,hashes in ((left,left_hashes),(right,right_hashes)):
        state=verify_adapter(path,profile,hashes)
        require(state['tensors']==992 and state['parameters']==58363904,'Verify both complete restored adapters')
    dest.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage=Path(tmp)/'output'; stage.mkdir(mode=0o700)
        adapter=stage/'adapter';adapter.mkdir(mode=0o700)
        shutil.copyfile(left/FILES[0],adapter/FILES[0])
        with safe_open(left/FILES[1],framework='np',device='cpu') as l, safe_open(right/FILES[1],framework='np',device='cpu') as r:
            geometry=measure(l,r,adapter/FILES[1],stage/'per-module.json')
        hashes={k:sha256(adapter/k) for k in FILES}
        verify_adapter(adapter,profile,hashes)
        (stage/'geometry.json').write_text(json.dumps({'geometry':geometry,'adapter_files_sha256':hashes},indent=2)+'\n')
        stage.rename(dest)
    return hashes


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ('left','right','out'):
        parser.add_argument('--'+field,type=Path,required=True)
    parser.add_argument('--design',type=Path,default=Path(__file__).with_name('design.json'))
    args=parser.parse_args()
    os.umask(0o077)
    print(json.dumps(compose(args.left,args.right,args.out,json.loads(args.design.read_bytes())),indent=2))
