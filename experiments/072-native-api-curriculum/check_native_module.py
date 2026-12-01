"""Check an official full exercise suite with its reference or your candidate on Linux."""
import argparse
import ast
from base64 import b64decode, b64encode
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from xml.etree import ElementTree

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from one_gpu_lm.evaluation.sandbox import Sandbox


REVISIONS = {'python': '479f11b44b02337b0413e805b948491c2179615a', 'javascript': 'e9f371a689e9393d0903b944da8a2d3deb4a7841', 'cpp': '3ad5d0e99c0972b7e429d30c9539954207238b37'}


def sha(data):
    return sha256(data).hexdigest()


def examples(language, code):
    """Expose at most two brief usage excerpts from test declarations, without reading a reference answer."""
    if language == 'python':
        lines = code.splitlines()
        tests = sorted((n for n in ast.walk(ast.parse(code)) if isinstance(n, ast.FunctionDef)
                        and n.name.startswith('test_')), key=lambda n: n.lineno)
        return '\n\n'.join('\n'.join(lines[n.lineno-1:min(n.end_lineno, n.lineno+8)]) for n in tests[:2])[:1200]
    pattern = r'^\s*(?:x?test|it)(?:\.skip)?\s*\(' if language == 'javascript' else r'^\s*TEST_CASE\s*\('
    starts = list(re.finditer(pattern, code, re.M))
    parts = []
    for i, match in enumerate(starts[:2]):
        end = starts[i+1].start() if i+1 < len(starts) else len(code)
        lines = code[match.start():end].strip().splitlines()
        parts.append('\n'.join(lines[:10]))
    return '\n\n'.join(parts)[:1200]


def build_task(lang, slug, root, assets):
    base = 'exercises/practice/' + slug + '/'
    provenance = {}
    def load(path):
        raw = root.get(base + path)
        provenance[base + path] = sha(raw)
        return raw.decode()
    files = json.loads(load('.meta/config.json'))['files']
    tests, refs, starters = (files.get(k, []) for k in ('test', 'example', 'solution'))
    if len(tests) != 1 or len(refs) not in (1, 2) or not starters:
        raise ValueError('unsupported file layout')
    if any('/' in f or not re.fullmatch(r'[\w.-]+', f) for f in starters + tests):
        raise ValueError('unsupported module layout')
    original_test = load(tests[0])
    if lang in ('python','javascript'):
        if len(starters) != 1 or len(refs) != 1:
            raise ValueError('multiple candidate modules')
        name = starters[0]
        target = load(refs[0])
    else:
        headers = [n for n in starters if n.endswith(('.h','.hpp'))]
        h = [n for n in refs if n.endswith(('.h','.hpp'))]
        impl = [n for n in refs if n.endswith('.cpp')]
        if len(headers) != 1 or len(h) != 1 or len(h)+len(impl) != len(refs):
            raise ValueError('unsupported C++ header interface')
        name = headers[0]
        target = load(h[0])
        if impl:
            body = load(impl[0])
            body = re.sub(r'(?m)^[ \t]*#[ \t]*include[ \t]*"' + re.escape(name) + r'"[ \t]*(?://[^\n]*)?(?:\n|$)', '', body)
            if re.search(r'(?m)^\s*#\s*include\s*"', body):
                raise ValueError('external local implementation header')
            target = target.rstrip() + '\n\n' + body.lstrip()
    if not target.strip():
        raise ValueError('empty candidate')
    docs = [load(n) for n in ('.docs/instructions.md','.docs/instructions.append.md') if base + n in root.files]
    if not docs: raise ValueError('no pinned instructions')
    starter = load(name)
    samples = examples(lang, original_test)
    if not samples: raise ValueError('no readable usage excerpt')
    role = {'python':'Python module','javascript':'JavaScript ES module','cpp':'self-contained C++17 header'}[lang]
    prompt = (f'Implement {name} as a {role}. Return only the complete file contents.\n\n'
              + '\n\n'.join(docs).strip() + '\n\nStarter file:\n' + starter.strip()
              + '\n\nUpstream usage excerpts:\n' + samples)
    support = {}
    if lang == 'cpp':
        for n in ('test/catch.hpp','test/tests-main.cpp'):
            if base + n not in root.files: raise ValueError('missing upstream test support')
            raw = root.get(base+n)
            support[n] = provenance[base+n] = sha(raw)
            if support[n] not in assets: assets[support[n]] = b64encode(raw).decode()
    if base+'LICENSE' in root.files:
        raw = root.get(base+'LICENSE')
        provenance[base+'LICENSE'] = sha(raw)
        assets.setdefault(sha(raw), b64encode(raw).decode())
    return {'id':lang+'-'+slug,'split':'train','language':lang,'exercise':slug,'prompt':prompt,
            'name':name,'starter':starter,'test_name':tests[0],'test':original_test,'support':support,
            'target':target.rstrip()+'\n','repository':'exercism/'+lang,'revision':root.revision,'files':provenance}


UNITTEST = """
import json,sys,unittest
sys.path.insert(0,'/work')
suite=unittest.defaultTestLoader.discover('/work',pattern=sys.argv[1])
result=unittest.TestResult()
suite.run(result)
print('NATIVE_SUITE='+json.dumps({'tests':result.testsRun,'failures':len(result.failures)+len(result.errors),
 'skipped':len(result.skipped)+len(result.expectedFailures)+len(result.unexpectedSuccesses),
 'loaded':not any(type(t).__name__=='_FailedTest' for t,e in result.errors)}))
"""


FLAGS = ['-std=c++17','-g0','-pthread','-DCATCH_CONFIG_NO_POSIX_SIGNALS','-DEXERCISM_RUN_ALL_TESTS']


JEST_CONFIG = json.dumps({'rootDir':'/work','testEnvironment':'node','transform':{},'cacheDirectory':'/tmp/jest'})


def read_file(path):
    return json.loads(path.read_bytes())


def counts(passed,failed,skipped,reason='completed'):
    return {'passed':passed,'failed':failed,'skipped':skipped,'tests':passed+failed+skipped,'reason':reason}


def diagnosed(result, fallback):
    detail=(result.get('stderr','')+'\n'+result.get('stdout','')).strip().splitlines()
    return dict(counts(0,0,0,result.get('reason',fallback) if result.get('reason')=='timeout' else fallback),
                detail='\n'.join(detail[-8:])[:1000])


def activate_jest(source):
    # Preserve names in import lists and modify declarations only.
    if re.search(r'\b(?:test|it|describe)\.(?:only|todo)\b|\b(?:fit|fdescribe)\s*\(',source):
        raise ValueError('focused or unimplemented test')
    source=re.sub(r'\b(xtest|xit|xdescribe)\b(?=\s*(?:\(|\.each\b))',
                  lambda m:{'xtest':'test','xit':'it','xdescribe':'describe'}[m[0]],source)
    return re.sub(r'\b(test|it|describe)\.skip\b',r'\1',source)


def score(sandbox,task,candidate,temp,assets,cache):
    lang=task['language']
    with tempfile.TemporaryDirectory(dir=temp) as directory:
        root=Path(directory)
        (root/task['name']).write_text(candidate)
        source=task['test']
        if lang=='javascript':
            source=activate_jest(source)
        (root/task['test_name']).write_text(source)
        if lang=='python':
            result=sandbox.execute(root,['/usr/bin/python3','-B','-I','-c',UNITTEST,task['test_name']],timeout=15)
            lines=[l.partition('=')[2] for l in result.get('stdout','').splitlines() if l.startswith('NATIVE_SUITE=')]
            if not result['ok'] or len(lines)!=1:return diagnosed(result,'runner_error')
            q=json.loads(lines[0])
            if not q['loaded']:return counts(0,0,0,'module_load_error')
            return counts(q['tests']-q['failures']-q['skipped'],q['failures'],q['skipped'])
        if lang=='javascript':
            (root/'package.json').write_text('{"type":"module"}')
            args=['/node','--experimental-vm-modules','--max-old-space-size=640','/node_modules/jest/bin/jest.js',
                  '--config',JEST_CONFIG,'--ci','--runInBand','--no-cache','--json',
                  '--outputFile=/work/test-output.json','--runTestsByPath','/work/'+task['test_name']]
            result=sandbox.execute(root,args,timeout=28,node=True)
            report=root/'test-output.json'
            if not report.is_file():return diagnosed(result,'runner_error')
            q=read_file(report)
            if q.get('numRuntimeErrorTestSuites') or len(q['testResults'])!=1 or q['numTotalTests']==0:
                return diagnosed(result,'module_load_error')
            p,f,s=q['numPassedTests'],q['numFailedTests'],q['numPendingTests']+q['numTodoTests']
            if p+f+s!=q['numTotalTests']:raise ValueError('inconsistent test count')
            return counts(p,f,s)
        support=task['support']
        for name, checksum in support.items():
            file=root/name
            file.parent.mkdir(parents=True,exist_ok=True)
            file.write_bytes(b64decode(assets[checksum]))
        obj=cache/(support['test/catch.hpp']+support['test/tests-main.cpp']+'.o')
        if not obj.exists():
            result=sandbox.execute(root,['/usr/bin/g++',*FLAGS,'-Os','-c','test/tests-main.cpp','-o','catch-main.o'],timeout=120)
            if not result['ok']:return diagnosed(result,'support_compile_error')
            shutil.copyfile(root/'catch-main.o',obj)
        else:os.link(obj,root/'catch-main.o')
        result=sandbox.execute(root,['/usr/bin/g++',*FLAGS,'-O0',task['test_name'],'catch-main.o','-o','suite'],timeout=50)
        if not result['ok']:return diagnosed(result,'compile_error')
        result=sandbox.execute(root,['/work/suite','-r','xml','-o','native.xml'],timeout=18)
        xml=root/'native.xml'
        if not xml.exists():return diagnosed(result,'runner_error')
        try: cases=ElementTree.parse(xml).findall('.//TestCase')
        except ElementTree.ParseError:return diagnosed(result,'invalid_test_output')
        expected=len(re.findall(r'(?m)^\s*TEST_CASE\s*\(',source))
        if len(cases)<expected:return counts(0,0,0,'incomplete_cpp_discovery')
        outcomes=[c.find('OverallResult') for c in cases]
        if any(c is None or c.get('success') not in ('true','false') for c in outcomes):return counts(0,0,0,'invalid_cpp_counts')
        passed=sum(c.get('success')=='true' for c in outcomes)
        return counts(passed,len(cases)-passed,0)


class Track:
    def __init__(self, checkout, revision):
        self.checkout = checkout
        self.revision = revision
        names = subprocess.check_output(['git','ls-tree','-r','-z','--name-only',revision],cwd=checkout)
        self.files = {p.decode() for p in names.split(bytes([0])) if p}

    def get(self, path):
        if path not in self.files:
            raise ValueError('Missing pinned track file: ' + path)
        return subprocess.check_output(['git','show',self.revision+':'+path],cwd=self.checkout)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--checkout', type=Path, required=True, help='Git checkout of the selected official Exercism track')
    cli.add_argument('--language', choices=('python','javascript','cpp'), required=True)
    cli.add_argument('--exercise', required=True, help='Practice exercise slug, for example leap')
    cli.add_argument('--candidate', type=Path, help='Complete module or header. The default uses the pinned reference.')
    cli.add_argument('--node', type=Path, help='Node binary for JavaScript')
    cli.add_argument('--jest-modules', type=Path, help='Installed node_modules directory containing Jest 30.2.0')
    cli.add_argument('--inspect-only', action='store_true', help='Report source identities without execution')
    args = cli.parse_args()
    if not re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*',args.exercise):
        cli.error('Expected one exercise slug')
    tree = Track(args.checkout.resolve(),REVISIONS[args.language])
    assets = {}
    item = build_task(args.language,args.exercise,tree,assets)
    code = args.candidate.read_text() if args.candidate else item['target']
    info = {'language':args.language,'exercise':args.exercise,'revision':tree.revision,
            'candidate_sha256':sha(code.encode()),'test_sha256':sha(item['test'].encode()),'tested':False}
    if args.inspect_only:
        print(json.dumps(info))
        return
    if not sys.platform.startswith('linux') or not shutil.which('bwrap'):
        cli.error('Native execution requires Linux and bubblewrap')
    mounts = []
    env = {}
    if args.language=='javascript':
        if not args.node or not args.jest_modules:
            cli.error('JavaScript execution requires --node and --jest-modules')
        if json.loads((args.jest_modules/'jest/package.json').read_bytes())['version']!='30.2.0':
            cli.error('This runner was measured with Jest 30.2.0')
        mounts = [(args.jest_modules,'/node_modules')]
        env = {'HOME':'/tmp','TMPDIR':'/tmp','CI':'1'}
    sandbox = Sandbox(args.node,readonly_mounts=mounts,environment=env,virtual_memory_gib=3,process_limit=1024)
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        result = score(sandbox,item,code,folder,assets,folder)
    ok = result['reason']=='completed' and result['passed']==result['tests']>=3 and not result['skipped']
    info.update(tested=True,all_passed=ok,result=result)
    print(json.dumps(info))
    if not ok:
        raise SystemExit(1)


if __name__=='__main__':
    main()
