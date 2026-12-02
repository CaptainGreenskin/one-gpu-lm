"""Summarize anonymous physical preference evidence without evaluating development examples."""
from collections import Counter
from statistics import median


def summarize(rows):
    if not rows:
        raise ValueError('Require at least one measured preference pair')
    by={}
    for group in ('all',*sorted({r['language'] for r in rows})):
        chosen=[r for r in rows if group=='all' or r['language']==group]
        nums=[]
        for r in chosen:
            n=int(r['reference_tokens']);m=int(r['served_tokens'])
            if not (0<n<=512 and 0<m<512 and int(r['reference_native_assertions'])>0):
                raise ValueError('A pair falls outside the registered token or execution budget')
            good,runs=r['failed_tests'],r['completed_tests']
            if r['native_evidence']=='assertion_abort':
                if good!='' or runs!='' or r['language']!='cpp':
                    raise ValueError('A C++ assertion abort does not measure the full case pass rate')
                subset='cpp_assertion_abort'
            else:
                if not (0<int(good)<=int(runs)) or r['native_evidence']!='completed_cases':
                    raise ValueError('Expected real completed and failed native tests')
                subset='some_tests_failed' if int(good)<int(runs) else 'all_tests_failed'
            nums.append((n,m,subset))
        counts=Counter(k for a,b,k in nums)
        by[group]={'pairs':len(chosen),'some_tests_failed':counts['some_tests_failed'],'all_tests_failed':counts['all_tests_failed'],
                   'cpp_assertion_abort':counts['cpp_assertion_abort'],'median_reference_tokens':median(a for a,b,k in nums),
                   'median_served_tokens':median(b for a,b,k in nums),'reference_shorter':sum(a<b for a,b,k in nums),
                   'reference_longer':sum(a>b for a,b,k in nums),'equal_length':sum(a==b for a,b,k in nums)}
        by[group].update(extraction_changed_output=sum(int(r['extraction_changed_output']) for r in chosen),
                         reference_shorter_than_tested_code_in_characters=sum(
                             int(r['reference_characters'])<int(r['tested_code_characters']) for r in chosen),
                         median_reference_characters=median(int(r['reference_characters']) for r in chosen),
                         median_tested_code_characters=median(int(r['tested_code_characters']) for r in chosen))
    return by
