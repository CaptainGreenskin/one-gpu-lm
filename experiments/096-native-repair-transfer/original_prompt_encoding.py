"""Recover labels on the original served prompt for native references and actual repair replies."""
from one_gpu_lm.common.agent_policy import validate_policy
from one_gpu_lm.common.runstate import identity_digest
from one_gpu_lm.common.tokenization import encode_prefix


def encode_item(tokenizer, profile, record):
    prefix,_=encode_prefix(tokenizer,record['messages'],profile['chat_template_kwargs'],validate_policy()['format'])
    if identity_digest(prefix)!=record['prefix_sha256'] or len(prefix)!=record['prefix_tokens']:
        raise ValueError('The unassisted prefix differs from the originally served input')
    if record['positive_ids'] is None:
        if record['positive_source']!='tested_source_reference':
            raise ValueError('Generated answers must use the tokens that were physically emitted')
        suffix=tokenizer.encode(record['positive']+tokenizer.eos_token,add_special_tokens=False)
        former=record['upstream_reference_encoding']
        if (len(suffix)!=former['target_tokens']
                or identity_digest([-100]*former['prefix_tokens']+suffix)!=former['labels_sha256']):
            raise ValueError('The reference continuation differs from its first native admission')
    else:
        suffix=record['positive_ids']
    if (not (0<len(prefix)<=8192 and 0<len(suffix)<=512) or suffix[-1]!=tokenizer.eos_token_id
            or set(suffix[:-1]).intersection(tokenizer.all_special_ids)
            or tokenizer.decode(suffix,skip_special_tokens=True)!=record['positive']):
        raise ValueError('The complete answer must exactly reconstruct a budgeted, properly terminated program')
    labels=[-100]*len(prefix)+suffix
    return {'module':record['module'],'source':record['positive_source'],'prefix_sha256':identity_digest(prefix),
            'input_tokens':len(prefix),'target_tokens':len(suffix),'target_ids':suffix,'target_ids_sha256':identity_digest(suffix),
            'ids_sha256':identity_digest(prefix+suffix),'labels_sha256':identity_digest(labels)}
