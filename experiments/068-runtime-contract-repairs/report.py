"""Validate the preregistration and reproduce the paired runtime repair summary."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from feedback import second_attempt


ROOT = Path(__file__).resolve().parent
ARMS = ('review', 'feedback')
NUMERIC = ('task', 'original_cases', 'original_pass', 'probe_cases', 'probe_pass',
           'previously_passing', 'preserved_cases', 'input_tokens', 'generated_tokens', 'hit_limit')


def verify_design():
    design = json.loads((ROOT/'collection-design.json').read_bytes())
    assert list(ARMS) == design['comparison_arms']
    assert sum(design['eligibility'].values()) == design['previously_reproduced_runtime_errors']
    included = design['eligibility']['included']
    assert included == design['original_training_tasks'] == sum(design['included_languages'].values())
    assert 2*included == design['training_functions']
    assert 6*included == design['additional_hidden_training_probes']
    assert design['native_assertions'] == 2*(design['original_native_cases']+design['additional_hidden_training_probes'])
    assert design['development_normalized_prompt_overlap'] == design['model_updates'] == design['final_test_accesses'] == 0
    assert not design['weights_public']
    case, outcome = {'input':['visible-input'], 'expected':'private-answer'}, {'diagnostic':'detail\nValueError: example'}
    texts = [second_attempt('spec','draft',case,outcome,arm) for arm in ARMS]
    assert all('spec' in s and 'draft' in s and 'private-answer' not in s for s in texts)
    assert 'visible-input' not in texts[0] and 'visible-input' in texts[1] and 'ValueError: example' in texts[1]
    return design


def complete(r):
    return r['original_pass']==r['original_cases'] and r['probe_pass']==r['probe_cases']


def summarize(rows, design):
    by = {arm:{} for arm in ARMS}
    for row in rows:
        r = {**row, **{field:int(row[field]) for field in NUMERIC}}
        arm, task = r['arm'],r['task']
        assert arm in by and task not in by[arm]
        assert 0 < r['input_tokens'] <= design['max_input_tokens']
        assert 0 < r['generated_tokens'] <= design['max_generated_tokens'] and r['hit_limit'] in (0,1)
        assert 0 <= r['preserved_cases'] <= r['previously_passing'] <= r['original_cases']
        assert r['preserved_cases'] <= r['original_pass'] <= r['original_cases']
        assert 0 <= r['probe_pass'] <= r['probe_cases'] == 6
        assert (r['reason']=='ok') == complete(r)
        by[arm][task]=r
    keys = set(range(1,design['original_training_tasks']+1))
    assert all(set(table)==keys for table in by.values())
    for task in keys:
        a,b = (by[arm][task] for arm in ARMS)
        assert all(a[k]==b[k] for k in ('language','original_cases','probe_cases','previously_passing'))
    totals, solutions, eligible = {},{},{}
    for arm,table in by.items():
        values = list(table.values())
        solutions[arm] = {task for task,r in table.items() if complete(r)}
        eligible[arm] = {task for task in solutions[arm] if not table[task]['hit_limit']}
        assert sum(r['original_cases'] for r in values)==design['original_native_cases']
        assert sum(r['previously_passing'] for r in values)==design['previously_passing_cases']
        totals[arm] = {'tasks':len(values),'all_cases_pass':len(solutions[arm]),'eligible_complete_answers':len(eligible[arm]),
                       'original_only_tasks_pass':sum(r['original_pass']==r['original_cases'] for r in values),
                       'original_cases_pass':sum(r['original_pass'] for r in values),
                       'new_probes_pass':sum(r['probe_pass'] for r in values),
                       'previously_passing_cases_retained':sum(r['preserved_cases'] for r in values),
                       'hit_generation_limit':sum(r['hit_limit'] for r in values),
                       'input_tokens':sum(r['input_tokens'] for r in values),
                       'generated_tokens':sum(r['generated_tokens'] for r in values),
                       'terminal_reasons':dict(sorted(Counter(r['reason'] for r in values).items()))}
    review, feedback = (solutions[arm] for arm in ARMS)
    return {'arms':totals,'both_pass':len(review&feedback),'feedback_only':len(feedback-review),
            'review_only':len(review-feedback),'neither_pass':len(keys-(review|feedback)),
            'distinct_tasks_with_eligible_answers':len(eligible['review']|eligible['feedback']),
            'total_new_model_calls':len(rows),'training_only':True,'optimizer_updates':0,'final_test_accesses':0}


def render(rows, directory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig,(left,right)=plt.subplots(1,2,figsize=(10,3.55),layout='constrained')
    for arm,mark,color in [('review','o','#465a86'),('feedback','s','#ae5529')]:
        values = [r for r in rows if r['arm']==arm]
        numeric = [{**r,**{c:int(r[c]) for c in NUMERIC}} for r in values]
        numeric.sort(key=lambda r:r['task'])
        fractions=[(r['original_pass']+r['probe_pass'])/(r['original_cases']+r['probe_cases']) for r in numeric]
        left.scatter([r['task']+(-0.09 if arm=='review' else 0.09) for r in numeric],fractions,
                     c=color,marker=mark,label=arm,s=34)
        costs=sorted(r['generated_tokens'] for r in numeric if complete(r))
        right.step([0,*costs,512],[0,*range(1,len(costs)+1),len(costs)],where='post',color=color,label=arm)
    left.set(xlabel='Training task',ylabel='Fraction of cases passed',ylim=(-0.04,1.04),title='Paired native scores')
    left.legend(loc='lower left',fontsize=9)
    right.set(xlabel='Generated tokens in the second attempt',ylabel='Completely repaired tasks',xlim=(0,512),
              ylim=(-0.2,len(rows)//2+0.2),title='Completions by answer length')
    for ax in (left,right):
        ax.grid(axis='y',alpha=0.25)
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(directory/'paired-recovery.png',dpi=170)
    plt.close(fig)


def verify_evidence(directory, rows, design, summary):
    audit=json.loads((directory/'execution-audit.json').read_bytes())
    intake=json.loads((directory/'distillation-intake.json').read_bytes())
    with (directory/'draft-comparison.csv').open(newline='') as stream:
        copies=[{k:int(v) for k,v in row.items()} for row in csv.DictReader(stream)]
    assert {r['task'] for r in copies}==set(range(1,design['original_training_tasks']+1))
    assert len(copies)==audit['distinct_verified_prefix_pairs']==design['original_training_tasks']
    assert all(row['distinct_verified_prefixes']==1 for row in copies)
    assert audit['original_prompt_plus_draft_review']==sum(r['review_copied'] for r in copies)
    assert audit['original_prompt_plus_draft_and_error']==sum(r['feedback_copied'] for r in copies)
    assert audit['between_arm_identical_code']==sum(r['identical_between_arms'] for r in copies)
    assert audit['physical_second_attempt_calls']==audit['matched_payload_and_serving_prefixes']==len(rows)
    assert audit['replayed_native_case_executions']==design['native_assertions']
    assert audit['independently_repaired_reference_checks']==audit['pinned_original_reference_checks']==design['native_assertions']//2
    assert sum(x['eligible_complete_answers'] for x in summary['arms'].values())==intake['complete_below_cap_answers']
    assert intake['distinct_original_tasks']==summary['distinct_tasks_with_eligible_answers']
    assert intake['distinct_original_tasks']<=intake['distinct_training_targets']<=intake['complete_below_cap_answers']
    assert intake['matched_original_prefixes']==intake['distinct_training_targets']
    assert intake['optimizer_updates']==audit['optimizer_updates']==intake['final_test_accesses']==audit['final_test_accesses']==0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write',action='store_true')
    args=parser.parse_args()
    design=verify_design()
    for path in sorted(ROOT.glob('results/*/attempts.csv')):
        with path.open(newline='') as stream:
            rows=list(csv.DictReader(stream))
        summary=summarize(rows,design)
        location=path.with_name('summary.json')
        if args.write:
            location.write_text(json.dumps(summary,indent=2)+'\n')
            render(rows,path.parent)
        else:
            assert json.loads(location.read_bytes())==summary
            assert path.with_name('paired-recovery.png').stat().st_size > 0
            verify_evidence(path.parent,rows,design,summary)
    print('Paired runtime repair contract verified.')


if __name__=='__main__':
    main()
