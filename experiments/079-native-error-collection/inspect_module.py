"""Show which of your Python doctests failed and how their outputs differ."""
import argparse
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[1]))
from one_gpu_lm.evaluation.sandbox import Sandbox


def inspect_module(program, examples):
    probe = (ROOT / 'diagnose_doctest_outcomes.py').read_text()
    with TemporaryDirectory(prefix='native-label-review-') as directory:
        folder = Path(directory)
        shutil.copyfile(program, folder / 'candidate.py')
        shutil.copyfile(examples, folder / 'suite.txt')
        result = Sandbox().execute(folder, ['/usr/bin/python3', '-B', '-I', '-c', probe], timeout=12)
    if not result['ok']:
        raise RuntimeError(result.get('stderr','').strip() or result['reason'])
    scores = json.loads(result['stdout'])
    if scores['tested'] == 0 or not 0 <= scores['failed'] <= scores['tested'] or len(scores['mismatches']) != scores['failed']:
        raise ValueError('Expected at least one doctest and one diagnostic per failed example')
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('program', type=Path, help='Python module to evaluate')
    parser.add_argument('examples', type=Path, help='Text file with Python doctest examples')
    args = parser.parse_args()
    try:
        scores = inspect_module(args.program, args.examples)
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f'Could not evaluate the fixture: {error}\n')
    print(json.dumps(scores, ensure_ascii=False, indent=2))
    return int(scores['failed'] != 0)


if __name__ == '__main__':
    raise SystemExit(main())
