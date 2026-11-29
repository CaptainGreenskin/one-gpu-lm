"""Recompute the published 065 training and function-development results on CPU."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory


EXPERIMENT = Path(__file__).resolve().parent
CONTROLS = ('base', '060', '062')
MODELS = (*CONTROLS, '065')
SUITES = ('initial', 'composed', 'independent')


def read_json(path):
    return json.loads(path.read_bytes())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def check_training(folder, design, registration):
    data = read_json(folder / 'measurements.json')
    summary = read_json(folder / 'summary.json')
    metrics, pairs, updates = data['metrics'], data['records'], data['updates']
    freeze, recipe = design['pair_freeze'], design['recipe']
    check(metrics['complete'] is True and data['final_test_opened'] is False and data['weights_public'] is False
          and metrics['development_scores'] == 0 and data['protocol_sha256'] == metrics['protocol_sha256']
          == registration['protocol_sha256'] == summary['protocol_sha256']
          and metrics['data_sha256'] == freeze['rows_sha256']
          and data['integrity_sha256'] == summary['integrity_sha256'], 'Training registration mismatch')
    check(len(pairs) == registration['pairs'] == freeze['pairs'] == metrics['action_records_consumed']
          == summary['pairs'] and len(updates) == design['optimizer_updates'] == metrics['optimizer_steps']
          == summary['optimizer_updates'] and Counter(r['language'] for r in pairs) == freeze['language_counts'],
          'Training pair or update counts differ')
    for filename, records in (('pairs.csv', pairs), ('updates.csv', updates)):
        with (folder / filename).open(encoding='utf-8', newline='') as stream:
            check(list(csv.DictReader(stream)) == [{k: str(v) for k, v in r.items()} for r in records],
                  f'{filename} differs from measurements.json')
    windows = Counter()
    for slot, row in enumerate(pairs, 1):
        step = (slot - 1) // recipe['pairs_per_update'] + 1
        check(row['slot'] == slot and row['update'] == step, 'Pair outside its registered update')
        x = -recipe['beta'] * (row['policy_margin'] - row['reference_margin'])
        expected = max(x, 0) + math.log1p(math.exp(-abs(x)))
        check(math.isfinite(x) and math.isclose(row['loss'], expected, rel_tol=1e-6, abs_tol=1e-7),
              f'DPO loss mismatch at pair {slot}')
        windows[step] += 1
    check([(row['step'], row['records']) for row in updates] == list(sorted(windows.items())),
          'Optimizer windows differ from their constituent pairs')
    check(all(math.isfinite(row['seconds']) and row['seconds'] >= 0 for row in updates),
          'Invalid optimizer timing')
    return data


def function_rows(path):
    with path.open(encoding='utf-8', newline='') as stream:
        return [dict(row, slot=int(row['slot']), passed=int(row['passed']), output_tokens=int(row['output_tokens']))
                for row in csv.DictReader(stream)]


def check_functions(folder, prior, design, training_integrity):
    summary = read_json(folder / 'summary.json')
    rows = function_rows(folder / 'matched-functions.csv')
    recipe = design['function_development']
    sizes = dict(zip(SUITES, recipe['cohorts'], strict=True))
    limit = recipe['max_generated_tokens']
    check(summary['training_integrity_sha256'] == training_integrity
          and summary['previous_report_commit'] == design['development_control_commit']
          and summary['maximum_output_tokens'] == limit and summary['maximum_input_tokens'] == recipe['max_input_tokens']
          and summary['calls_per_task'] == recipe['calls_per_task'] == 1, 'Function evaluation protocol mismatch')
    keys = {(suite, slot, arm) for suite, size in sizes.items() for slot in range(1, size + 1) for arm in MODELS}
    by_key = {(r['suite'], r['slot'], r['model']): r for r in rows}
    check(keys == by_key.keys() and len(rows) == len(keys) and all(
        r['passed'] in (0, 1) and 0 <= r['output_tokens'] <= limit for r in rows), 'Invalid matched function rows')
    controls = [r for r in rows if r['model'] in CONTROLS]
    original = function_rows(prior)
    archived = {(r['suite'], r['slot'], r['model']): r for r in original}
    check(len(original) == len(controls) == summary['archived_control_generations']
          and all(archived.get((r['suite'], r['slot'], r['model'])) == r for r in controls),
          'Archived controls differ from the 062 release')
    check(sum(sizes.values()) == summary['tasks'] == summary['new_generations']
          and summary['final_test_accesses'] == 0 and summary['weights_public'] is False,
          'Function development coverage mismatch')
    observed = {}
    for suite, size in sizes.items():
        slots = range(1, size + 1)
        check(all(len({by_key[suite, i, arm]['language'] for arm in MODELS}) == 1 for i in slots),
              'Language differs across arms for the same slot')
        passed = {arm: {i for i in slots if by_key[suite, i, arm]['passed']} for arm in MODELS}
        candidate = passed['065']
        observed[suite] = {
            'tasks': size, 'passes': {arm: len(wins) for arm, wins in passed.items()},
            'budget_hits': dict(Counter(r['model'] for r in rows if r['suite'] == suite and r['output_tokens'] == limit)),
            '065_paired': {arm: {'gains': len(candidate - passed[arm]), 'regressions': len(passed[arm] - candidate)}
                           for arm in CONTROLS},
        }
    check(observed == summary['paired_results'], 'Recomputed function comparisons differ from the published summary')
    return rows, observed


def training_plot(path, pairs, updates):
    from matplotlib import pyplot as plt

    fig, (loss, timing) = plt.subplots(1, 2, figsize=(8.5, 3.3), layout='constrained')
    steps = [r['step'] for r in updates]
    loss.scatter([r['update'] for r in pairs], [r['loss'] for r in pairs], color='#24776d', alpha=.33,
                 label='Individual pair')
    loss.plot(steps, [mean(r['loss'] for r in pairs if r['update'] == step) for step in steps],
              marker='o', color='#24776d', label='Window mean')
    loss.set(xlabel='Optimizer update', ylabel='DPO training loss', xticks=steps)
    loss.legend(frameon=False, fontsize=8)
    timing.bar(steps, [r['seconds'] for r in updates], color='#60758b', width=.54)
    timing.set(xlabel='Optimizer update', ylabel='Seconds per update', xticks=steps)
    for ax in (loss, timing):
        ax.grid(axis='y', alpha=.25)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def function_plot(path, rows, sizes, limit):
    import matplotlib
    from matplotlib import pyplot as plt

    styles = (('27B base', '#4a657b', '--'), ('060 LoRA', '#157966', ':'), ('062 LoRA', '#563b9e', '-'),
              ('065 DPO', '#206c61', '-'))
    titles = ('Initial functions', 'Composed functions', 'Independent functions')
    with matplotlib.rc_context({'svg.hashsalt': '065-function-development'}):
        fig, axes = plt.subplots(1, 3, figsize=(11.8, 4.1), layout='constrained')
        for ax, suite, size, title in zip(axes, SUITES, sizes, titles, strict=True):
            for arm, (label, color, style) in zip(MODELS, styles, strict=True):
                lengths = sorted(r['output_tokens'] for r in rows if r['suite'] == suite and r['model'] == arm and r['passed'])
                ax.step([0, *lengths, limit], [0, *range(1, len(lengths) + 1), len(lengths)],
                        where='post', label=label, color=color, linestyle=style, linewidth=1.9)
            ax.set(title=title, xlim=(0, limit), ylim=(0, size + .5), xticks=range(0, limit + 1, 128),
                   xlabel='Generated tokens in completed response')
            ax.grid(axis='y', alpha=.25)
        axes[0].set_ylabel('Cumulative passed tasks')
        axes[1].legend(loc='upper left', frameon=False)
        fig.savefig(path, metadata={'Date': None})
        plt.close(fig)
    path.write_text('\n'.join(line.rstrip() for line in path.read_text(encoding='utf-8').splitlines()) + '\n',
                    encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--figures', type=Path, help='also regenerate training.png and passes-by-response-length.svg')
    args = parser.parse_args()
    registration = read_json(EXPERIMENT / 'training-registration.json')
    design_bytes = (EXPERIMENT / 'design.json').read_bytes()
    check(hashlib.sha256(design_bytes).hexdigest() == registration['design_sha256'], 'Training design mismatch')
    design = json.loads(design_bytes)
    results = EXPERIMENT / 'results'
    functions = '2026-11-29-function-development'
    data = check_training(results / '2026-11-29-training', design, registration)
    prior = EXPERIMENT.parent / '062-semantic-repair-sft' / 'results' / functions / 'matched-functions.csv'
    rows, comparisons = check_functions(results / functions, prior, design, data['integrity_sha256'])
    if args.figures:
        import matplotlib
        matplotlib.use('Agg')
        args.figures.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.figures) as temporary:
            stage = Path(temporary)
            training_plot(stage / 'training.png', data['records'], data['updates'])
            recipe = design['function_development']
            function_plot(stage / 'passes-by-response-length.svg', rows, recipe['cohorts'], recipe['max_generated_tokens'])
            for output in stage.iterdir():
                output.replace(args.figures / output.name)
    totals = {arm: sum(s['passes'][arm] for s in comparisons.values()) for arm in MODELS}
    versus_base = {key: sum(s['065_paired']['base'][key] for s in comparisons.values())
                   for key in ('gains', 'regressions')}
    print(json.dumps({'training_pairs': len(data['records']), 'optimizer_updates': len(data['updates']),
                      'function_passes': totals, '065_vs_base': versus_base, 'function_comparisons': comparisons},
                     indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
