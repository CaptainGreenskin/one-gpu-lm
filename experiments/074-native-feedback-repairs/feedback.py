"""Extract one actual native failure for a second attempt at a training module."""
from collections import defaultdict, deque
from hashlib import sha256
import json
import re
from xml.etree import ElementTree


ARMS = ('review', 'feedback')
ELIGIBLE = {'partial', 'wrong_answer', 'compile_error', 'module_load_error'}
MAX_FEEDBACK_CHARS = 480
MAX_REPAIR_MODULES = 18
OUTCOMES = ('passed', 'failed', 'skipped', 'tests', 'reason')
PY_OBSERVATION = """
items = result.failures + result.errors
if items:
    test, traceback_text = items[0]
    with open('/work/.observed-test.json', 'w') as stream:
        json.dump([test.id(), traceback_text], stream)
"""


def clean(value):
    value = re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]', '', value)
    return ' '.join(value.split())


def excerpt(label, detail):
    label = clean(label)[:100]
    detail = clean(detail)
    if not detail:
        return ''
    return (label + ' — ' + detail if label else detail)[:MAX_FEEDBACK_CHARS]


def python_failure(root):
    path = root/'.observed-test.json'
    if not path.is_file():
        return ''
    name, traceback_text = json.loads(path.read_bytes())
    # The unit-test harness includes its own source lines in a traceback. Keep
    # the actual exception or assertion, omitting its call stack.
    lines = [line.strip() for line in traceback_text.splitlines() if line.strip()]
    matches = [i for i,line in enumerate(lines)
               if re.match(r'^[\w.]+(?:Error|Exception|Interrupt|Exit)(?:\s*:|$)', line)]
    if not matches:
        return ''
    start=matches[-1]
    return excerpt(name, ' '.join(lines[start:start+3]))


def jest_failure(root):
    path = root/'test-output.json'
    if not path.is_file():
        return ''
    suites = json.loads(path.read_bytes()).get('testResults') or []
    for suite in suites:
        for check in suite.get('assertionResults', ()):
            if check['status'] != 'failed':
                continue
            message = '\n'.join(check.get('failureMessages') or [])
            lines = [clean(line) for line in message.splitlines() if clean(line)]
            lines = [line for line in lines if not line.startswith(('at ', '● '))]
            return excerpt(check.get('fullName', ''), ' '.join(lines[:8]))
        if suite.get('status') == 'failed':
            message = suite.get('message') or ''
            line = next((clean(s) for s in message.splitlines() if re.search(r'\w*Error\s*:', s)), '')
            return excerpt('Module load', line)
    return ''


def cpp_failure(root):
    path = root/'native.xml'
    if not path.is_file():
        return ''
    for case in ElementTree.parse(path).findall('.//TestCase'):
        overall = case.find('OverallResult')
        if overall is None or overall.get('success') != 'false':
            continue
        for failure in case.iter():
            if failure.tag == 'Expression' and failure.get('success')=='false':
                original = failure.findtext('Original', '').strip()
                actual = failure.findtext('Expanded', '').strip()
                return excerpt(case.get('name', ''), original + (' evaluated to ' + actual if actual else ''))
            if failure.tag in ('Exception', 'Failure', 'FatalErrorCondition') and failure.text:
                return excerpt(case.get('name', ''), failure.text)
    return ''


class ObservationRunner:
    """Delegate to the same sandbox, preserving the checker verdict."""

    def __init__(self, sandbox, checker):
        self.sandbox = sandbox
        self.checker = checker
        self.observation = ''

    def execute(self, root, command, **kwargs):
        python = self.checker.UNITTEST in command
        if python:
            command = [c+PY_OBSERVATION if c==self.checker.UNITTEST else c for c in command]
        result = self.sandbox.execute(root,command,**kwargs)
        if python:
            self.observation = python_failure(root)
        elif '--outputFile=/work/test-output.json' in command:
            self.observation = jest_failure(root)
        elif command[0]=='/usr/bin/g++' and not result['ok'] and '-c' not in command:
            line = next((line for line in result.get('stderr','').splitlines() if re.search(r'\berror:\s',line)), '')
            self.observation = excerpt('Compiler', line)
        elif command[0]=='/work/suite':
            self.observation = cpp_failure(root)
        return result

def select(rows, maximum=MAX_REPAIR_MODULES):
    """Use at most one initial failure per module, rotating language and outcome."""
    if len({r['slot'] for r in rows}) != len(rows) or maximum<1:
        raise ValueError('Expected unique registered module slots and a positive budget')
    groups=defaultdict(list)
    for row in rows:
        if row['split']!='train' or row['group'] not in ('seen','collection'):
            raise ValueError('The recovery cohort contains a reserved module')
        if row['eligible']:
            if row['outcome'] not in ELIGIBLE or not 0<row['generated_tokens']<512:
                raise ValueError('Invalid eligible training error')
            key = row['language'], row['outcome']
            order = sha256(('074-native-repair-order-v1/'+row['id']).encode()).hexdigest()
            groups[key].append((order, row['slot']))
    queues=[deque(i for _,i in sorted(group)) for _,group in sorted(groups.items())]
    selected=[]
    while len(selected)<maximum and any(queues):
        for queue in queues:
            if queue and len(selected)<maximum:
                selected.append(queue.popleft())
    return selected


def payload(prompt, draft, observation, arm):
    if not prompt or not draft or not observation or arm not in ARMS or len(observation)>MAX_FEEDBACK_CHARS:
        raise ValueError('Expected the original prompt, draft and one observed native failure')
    instruction='Review your previous implementation against the original specification. Return only the complete corrected file.'
    if arm=='feedback':
        instruction='The native runner reported this failure.\n'+observation+'\n\n'+instruction
    return {'operation':'generate','messages':[{'role':'user','content':prompt},{'role':'assistant','content':draft},
            {'role':'user','content':instruction}],'max_input_tokens':8192,'max_new_tokens':512}
