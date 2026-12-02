"""Print the recent coding-model comparison using the public one-call development records."""
import csv
import json
import os
from pathlib import Path


MODELS = ('085', '086', '088', '091', '092', '094')
SUITES = {'原有 27 题': {'initial', 'composed', 'independent'}, '另留 9 题': {'fresh'}, '迁移 12 题': {'transfer'}}
SIZES = (27, 9, 12)
MATCH = ('model_id', 'revision', 'fixtures_sha256', 'inputs_sha256', 'evaluation_profile_sha256',
         'condition', 'calls_per_function', 'max_input_tokens', 'max_output_tokens')


def panel(experiment, name):
    path, = experiment.glob('results/*-function-development/paired-scores.csv')
    with path.open(newline='', encoding='utf-8') as source:
        rows = [row for row in csv.DictReader(source) if row['model'] == name]
    identities = {}
    passed = set()
    for row in rows:
        task = row['suite'], int(row['slot'])
        if task in identities or row['condition'] != 'code_only' or row['native_replay_agrees'] != 'True':
            raise ValueError(f'{name}: duplicate request, changed serving condition or inconsistent grade')
        if row['passed'] not in ('True', 'False') or (row['passed'] == 'True') != (row['passed_cases'] == row['cases']):
            raise ValueError(f'{name}: whole-program result disagrees with the cases')
        identities[task] = (row['language'], row['source'], int(row['input_tokens']), int(row['cases']))
        if row['passed'] == 'True':
            passed.add(task)
    if len(rows) != sum(SIZES):
        raise ValueError(f'{name}: missing model replies')
    return identities, passed, path


def render(project, models=MODELS):
    identity = None
    protocol = None
    base = None
    results, sources = {}, {}
    for name in models:
        experiment, = (project/'experiments').glob(name + '-*')
        spec = json.loads((experiment/'function-development.json').read_bytes())
        key = tuple(spec[k] for k in MATCH)
        actual, passed, source = panel(experiment, name)
        baseline_ids, baseline_passes, _ = panel(experiment, 'base')
        if spec['requests'] != {name: 48} or key[-4:] != ('code_only', 1, 8192, 512):
            raise ValueError('Expected the original one-call serving budget')
        if identity is None:
            identity, protocol, base = actual, key, baseline_passes
        if actual != identity or baseline_ids != identity or base != baseline_passes or key != protocol:
            raise ValueError('The model, input fixtures, examples, serving profile or common baseline differ')
        results[name], sources[name] = passed, source
    groups = [{task for task in identity if task[0] in suites} for suites in SUITES.values()]
    if tuple(map(len, groups)) != SIZES:
        raise ValueError('The development suites have changed')
    latest = models[-1]
    folder = sources[latest].parent
    lines = ['# 最近的候选在哪些开发题上取得了进展？', '',
             '每套权重都对同样的 48 道开发题各作答一次。输入上限为 8,192 个 token，输出上限为 512 个 token。程序须通过全部用例，且两次执行的结果一致。各行使用相同的输入清单、测试用例和部署提示，底座成绩只列一次。', '',
             '| 权重与逐题结果 | 原有 27 题 | 另留 9 题 | 迁移 12 题 | 通过函数开发门槛 |',
             '|---|---:|---:|---:|---|']
    for name, passed in [('底座', base), *results.items()]:
        a, b, c = (len(passed & group) for group in groups)
        link = os.path.relpath(sources.get(name, sources[latest]), start=folder)
        lines.append(f'| [{name}]({link}) | {a} | {b} | {c} | {"是" if a >= 17 and b >= 7 else "否"} |')
    lines.extend(['', '函数开发门槛要求同一套权重在原有题至少通过 17 道，在另留题至少通过 7 道。迁移题单列。', '',
                  f'| 题组 | 每个候选都通过 | 部分候选通过 | 所有候选都失败 | {latest} 首次解出 | {latest} 失去此前各版都通过的题 |',
                  '|---|---:|---:|---:|---:|---:|'])
    every = set.intersection(*results.values())
    any_candidate = set.union(*results.values())
    earlier = [results[name] for name in models[:-1]]
    first_success = results[latest]-set.union(*earlier)
    lost = set.intersection(*earlier)-results[latest]
    for label, group in zip(SUITES, groups):
        lines.append(f'| {label} | {len(every & group)} | {len((any_candidate-every) & group)} | {len(group-any_candidate)} | '
                     f'{len(first_success & group)} | {len(lost & group)} |')
    lines.extend(['', f'最后两列将 {latest} 与此前 {len(earlier)} 个候选逐题比较。另留的 9 道题已被反复用于开发决策，'
                  '一道题就占该组的 11.1 个百分点。判断发布资格还需要仓库开发对照和独立最终验收。',
                  '', '[用公开 CSV 重新生成本表](../../checkpoint_history.py)'])
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    print(render(Path(__file__).resolve().parents[2]), end='')
