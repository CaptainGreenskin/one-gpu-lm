"""Training-time counterexamples for distilling an ordinary one-turn response."""

import json


def grounded_prompt(specification, failed, observed, passed=None):
    def example(case):
        return json.dumps({'input':case['input'],'expected':case['expected']},ensure_ascii=False,separators=(',',':'))

    lines=[specification,'','A previous implementation failed this training case.',example(failed),
           'Observed in that implementation: '+json.dumps(observed,ensure_ascii=False,separators=(',',':'))]
    if passed is not None:
        lines.extend(['It already handled this other training case correctly.',example(passed)])
    lines.extend(['Write the complete implementation from the specification. Respect the exact input and return types. '
                  'Your implementation must generalize to other inputs. Return only code.'])
    return '\n'.join(lines)
