"""Build a matched pair of second-attempt requests from a training execution."""

import json
import re


def second_attempt(prompt, code, case, outcome, arm):
    """The feedback variant receives one actual input and one exception line."""
    if arm not in ('review', 'feedback'):
        raise ValueError('Unknown collection arm')
    observation = ''
    if arm == 'feedback':
        lines = outcome['diagnostic'].splitlines()
        error = next((line.strip() for line in reversed(lines)
                      if re.match(r'^[\w.]*Error:', line.strip())), '')
        details = error or 'The process exited without returning a JSON result.'
        observed_input = json.dumps(case['input'], ensure_ascii=False, separators=(',',':'))
        observation = ('\nOne actual native execution failed on JSON input ' +
                       observed_input + '.\nObserved diagnostic: ' + details + '\n')
    return (prompt + '\n\nYour previous implementation was:\n```\n' + code +
            '\n```\n' + observation + '\nReview the previous implementation against the specification. '
            'Return a complete corrected implementation of solve(data) in the requested language.')
