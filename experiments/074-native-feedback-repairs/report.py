"""Check the prospective training-only collection and recompute paired repair outcomes."""
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

from feedback import ARMS, ELIGIBLE, MAX_FEEDBACK_CHARS, MAX_REPAIR_MODULES, payload, select


ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]


def comparison(rows):
    pairs={}
    for r in rows:
        slot,arm=int(r['slot']),r['arm']
        if (slot,arm) in pairs or arm not in ARMS or r['initial_outcome'] not in ELIGIBLE:
            raise ValueError('Duplicate or invalid scored treatment')
        pairs[slot,arm]=r
    slots=sorted({s for s,_ in pairs})
    if set(pairs)!={(s,a) for s in slots for a in ARMS}:
        raise ValueError('Each enrolled slot needs both native scores')
    hits={arm:set() for arm in ARMS}
    for slot in slots:
        review,feedback=(pairs[slot,a] for a in ARMS)
        if any(review[k]!=feedback[k] for k in ('language','tests','initial_outcome')):
            raise ValueError('Both treatments must use the same first draft and suite')
        for arm in ARMS:
            r=pairs[slot,arm]
            passed=(int(r['tests_observed'])==int(r['tests'])==int(r['passed_tests'])
                    and int(r['skipped'])==0 and r['native_reason']=='completed')
            if passed!=(r['outcome']=='passed') or not 0<int(r['input_tokens'])<=8192 or not 0<=int(r['generated_tokens'])<=512:
                raise ValueError('Inconsistent native grade or generation budget')
            if passed:hits[arm].add(slot)
    return {'paired_tasks':len(slots),'passed':{a:len(hits[a]) for a in ARMS},'both':len(hits['review']&hits['feedback']),
            'feedback_only':len(hits['feedback']-hits['review']),'review_only':len(hits['review']-hits['feedback']),
            'neither':len(set(slots)-hits['review']-hits['feedback']),
            'outcomes':{a:dict(Counter(pairs[s,a]['outcome'] for s in slots)) for a in ARMS}}


def main():
    rules=json.loads((ROOT/'collection-rules.json').read_bytes())
    design=json.loads((ROOT/'implementation.json').read_bytes())
    assert rules['maximum_selected_training_modules']==MAX_REPAIR_MODULES
    assert rules['maximum_observation_characters']==MAX_FEEDBACK_CHARS and set(rules['eligible_native_outcomes'])==ELIGIBLE
    assert rules['arms']==list(ARMS) and rules['requests_per_selected_module_per_arm']==1
    assert rules['registered_training_inputs']['training_modules']==88 and rules['registered_training_inputs']['development_prompt_overlap']==0
    assert rules['draft_must_finish_below_output_cap'] and rules['repeat_native_counts_and_reason_must_match']
    for p,checksum in design['sources_sha256'].items():
        assert sha256((REPO/p).read_bytes()).hexdigest()==checksum
    example={a:payload('Original task','Earlier draft','One observed mismatch',a) for a in ARMS}
    assert example['review']['messages'][:2]==example['feedback']['messages'][:2]
    assert example['review']['messages'][-1]['content'] in example['feedback']['messages'][-1]['content']
    assert 'One observed mismatch' not in example['review']['messages'][-1]['content']
    sample=[dict(slot=i,id=str(i),group='seen',split='train',language=('cpp','python','javascript')[i%3],
                 eligible=True,outcome='partial',generated_tokens=22) for i in range(25)]
    assert len(select(sample))==MAX_REPAIR_MODULES and select(sample)==select(list(reversed(sample)))
    for table in ROOT.glob('results/*/repair-scores.csv'):
        with table.open(newline='') as f: rows=list(csv.DictReader(f))
        result=json.loads((table.parent/'summary.json').read_bytes())
        assert comparison(rows)==result['comparison'] and len(rows)==result['physical_requests']
        assert result['training_modules_reviewed']==88 and result['optimizer_updates']==result['final_test_accesses']==0
        assert result['training_pairs']==sum(result['positive_sources'].values())
    print('Verified the native repair rules and available measured paired scores.')


if __name__=='__main__':
    main()
