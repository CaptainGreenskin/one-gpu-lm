"""Compare CPU tensor contents independently of the safetensors container header."""
import argparse
import hashlib
import json
import math


def compare(first, second):
    import torch
    from safetensors import safe_open

    torch.set_num_threads(1)
    digests=[hashlib.sha256(),hashlib.sha256()]
    tensors=elements=unequal_values=unequal_tensors=0
    max_abs=delta_sq=reference_sq=0.0
    with safe_open(str(first),framework='pt',device='cpu') as left, safe_open(str(second),framework='pt',device='cpu') as right:
        names=sorted(left.keys())
        if not names or names!=sorted(right.keys()):
            raise ValueError('Both adapters must have the same nonempty set of tensor names')
        for name in names:
            a,b=left.get_tensor(name).contiguous(),right.get_tensor(name).contiguous()
            if a.shape!=b.shape or a.dtype!=b.dtype or not a.is_floating_point():
                raise ValueError('Incompatible adapter tensor shape or type')
            header=json.dumps([name,str(a.dtype),list(a.shape)],ensure_ascii=False,separators=(',',':')).encode()
            for x,hash_state in zip((a,b),digests,strict=True):
                if not torch.isfinite(x).all():
                    raise ValueError('An adapter contains a nonfinite parameter')
                hash_state.update(len(header).to_bytes(8,'big'))
                hash_state.update(header)
                hash_state.update(x.view(torch.uint8).numpy().tobytes())
            mismatch=int((a!=b).sum())
            x=a.double()
            diff=b.double()-x
            tensors+=1
            elements+=a.numel()
            unequal_tensors+=int(mismatch>0)
            unequal_values+=mismatch
            max_abs=max(max_abs,float(diff.abs().max()))
            delta_sq+=float(diff.square().sum())
            reference_sq+=float(x.square().sum())
    return {'tensors':tensors,'elements':elements,'numerically_unequal_tensors':unequal_tensors,
            'numerically_unequal_parameters':unequal_values,'max_absolute_difference':max_abs,
            'rms_difference':math.sqrt(delta_sq/elements),'relative_l2':math.sqrt(delta_sq/reference_sq) if reference_sq else None,
            'first_tensor_content_sha256':digests[0].hexdigest(),'retry_tensor_content_sha256':digests[1].hexdigest()}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first')
    parser.add_argument('second')
    args=parser.parse_args()
    print(json.dumps(compare(args.first,args.second),allow_nan=False))
