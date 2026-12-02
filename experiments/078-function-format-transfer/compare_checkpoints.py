"""Compare earlier adapters on the same 36 public development tasks."""
import csv
import json
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
NUMBERS = ("067", "069", "070", "071", "072", "074", "076")
SUITES = {"initial": 6, "composed": 12, "independent": 9, "fresh": 9}


def read_candidate(number):
    folders = sorted(HERE.parent.glob(f"{number}-*/results/*-function-development"))
    if len(folders) != 1:
        raise ValueError(f"Expected one function development report for {number}")
    folder = folders[0]
    name = "matched-functions.csv" if number in ("067", "069") else "development.csv"
    source = folder / name
    tables = {model: {} for model in ("base", "065", number)}
    expected = {(suite, slot) for suite, size in SUITES.items() for slot in range(1, size + 1)}
    with source.open(newline="") as stream:
        for row in csv.DictReader(stream):
            arm = tables[row["model"]]
            key = row["suite"], int(row["slot"])
            tokens = int(row["output_tokens"])
            if key in arm or row["passed"] not in ("0", "1") or not 0 <= tokens <= 512:
                raise ValueError(f"Duplicate or invalid measurement in {source.name}")
            arm[key] = row["passed"] == "1", row["language"], tokens
    if any(set(arm) != expected for arm in tables.values()):
        raise ValueError(f"Incomplete comparison for {number}")
    if any(tables[number][key][1] != tables["065"][key][1] for key in expected):
        raise ValueError(f"Language mismatch for {number}")
    return tables, source


def compare():
    answers = {}
    sources = {}
    for number in NUMBERS:
        arms, source = read_candidate(number)
        for model in ("base", "065"):
            if model in answers and answers[model] != arms[model]:
                raise ValueError(f"Historical {model} control changed in {number}")
            answers[model] = arms[model]
        answers[number] = arms[number]
        sources[number] = source

    solved = {model: {task for task, receipt in arm.items() if receipt[0]}
              for model, arm in answers.items()}
    parent = solved["065"]
    rows = []
    for model, correct in solved.items():
        fresh = sum(suite == "fresh" for suite, _ in correct)
        rows.append({"model": model, "existing": len(correct) - fresh, "fresh": fresh,
                     "total": len(correct), "gains_vs_065": len(correct - parent),
                     "regressions_vs_065": len(parent - correct)})
    any_solved = set.union(*solved.values())
    prior = solved["base"] | parent
    return {
        "models": rows,
        "no_model_solved": len(answers["base"]) - len(any_solved),
        "all_models_solved": len(set.intersection(*solved.values())),
        "at_least_one_candidate_solved_beyond_both_controls": len(any_solved - prior),
        "sources": {key: "../" + str(path.relative_to(HERE.parent)) for key, path in sources.items()},
    }


def markdown(result):
    lines = [
        "# 七个候选在同一组 36 道函数开发题上的表现", "",
        "两组开发题沿用相同的 27 道和 9 道题，每题一次调用，最多输出 512 个 token。"
        "脚本核对七份报告的底座和 065 对照，逐题通过标记、语言和输出 token 数完全一致。", "",
        "| 模型 | 原有 27 题 | 另留 9 题 | 合计 /36 | 相对 065 新增通过 | 相对 065 退步 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in result["models"]:
        name = row["model"]
        label = f"[{name}]({result['sources'][name]})" if name in result["sources"] else name
        lines.append("| " + label + " | " + " | ".join(str(row[key]) for key in
                     ("existing", "fresh", "total", "gains_vs_065", "regressions_vs_065")) + " |")
    lines.extend([
        "", f"36 道题中，有 {result['all_models_solved']} 道所有模型都做对，"
        f"有 {result['no_model_solved']} 道所有模型都失败。七个候选合计还有 "
        f"{result['at_least_one_candidate_solved_beyond_both_controls']} 道题曾做对，而底座和 065 都做错。"
        "这些计数描述不同模型在哪些题上成功，实际部署的一次请求只使用一个模型。",
        "", "这 36 道题被多次用于开发。评估能否迁移到新题，还需要独立数据。"
        "078 在这 36 道之外另设了 12 道开发题。", "",
        "运行 `python3 experiments/078-function-format-transfer/compare_checkpoints.py --json` "
        "可从各轮公开的逐题 CSV 重新计算。", "",
    ])
    return "\n".join(lines)


if __name__ == "__main__":
    result = compare()
    if sys.argv[1:] == ["--json"]:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    elif sys.argv[1:] == ["--check"]:
        if (HERE / "previous-checkpoints.md").read_text() != markdown(result):
            raise SystemExit("The public checkpoint comparison differs from the paired measurements.")
        print("Verified seven checkpoints against both shared controls.")
    elif not sys.argv[1:]:
        sys.stdout.write(markdown(result))
    else:
        raise SystemExit("Use --json, --check, or no arguments to print Markdown.")
