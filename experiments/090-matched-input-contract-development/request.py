"""Build the measured single-function generation request using the public serving recipe."""
import argparse
import json
from pathlib import Path
import sys


def build(task_text, language, recipe):
    suffixes = recipe["append_in_order"].get(language)
    if suffixes is None:
        raise ValueError(f"Unsupported function language: {language}")
    content = task_text + "".join(recipe["suffixes"][key] for key in suffixes)
    return {
        "operation":"generate",
        "messages":[{"role":"user","content":content}],
        "max_input_tokens":recipe["max_input_tokens"],
        "max_new_tokens":recipe["max_output_tokens"],
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--language",required=True,choices=("python","javascript","cpp"))
    opts=parser.parse_args()
    recipe=json.loads(Path(__file__).with_name("inference-recipe.json").read_bytes())
    task_text=sys.stdin.buffer.read().decode("utf-8")
    if not task_text.strip():
        parser.error("Read the original task text from standard input")
    print(json.dumps(build(task_text,opts.language,recipe),ensure_ascii=False))


if __name__=="__main__":
    main()
