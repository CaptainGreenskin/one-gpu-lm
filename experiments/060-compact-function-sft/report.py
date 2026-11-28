"""Recreate the 060 training report from anonymized measurements."""

import argparse
import json
from pathlib import Path
import runpy


EXPERIMENT = Path(__file__).resolve().parent
PARENT_REPORT = EXPERIMENT.parent/'052-grounded-first-edit/report.py'


def render(directory, registration=EXPERIMENT/'training-registration.json'):
    summary = runpy.run_path(str(PARENT_REPORT))['render'](
        directory,registration,title='060 · 短函数实现与仓库修复混合训练')
    readme = directory/'README.md'
    text = readme.read_text(encoding='utf-8')
    readme.write_text(text.replace(' 个动作和 ', ' 条训练记录和 ',1),encoding='utf-8')
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('--registration',type=Path,default=EXPERIMENT/'training-registration.json')
    args=parser.parse_args()
    print(json.dumps(render(args.directory,args.registration),allow_nan=False))
