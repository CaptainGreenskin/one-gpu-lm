"""Measure overlap between new and earlier prompts without printing their text."""
import argparse
import json
from pathlib import Path
import re


def normalized(text):
    return " ".join(text.casefold().split())


def shingles(text, prefixes):
    for prefix in prefixes:
        if text == prefix or text.startswith(prefix + " "):
            text = text[len(prefix):]
            break
    words = re.findall(r"[^\W_]+", text)
    return {tuple(words[i:i + 5]) for i in range(len(words) - 4)}


def compare(new, prior, prefixes=()):
    if not new or not prior:
        raise ValueError("Supply both the new and the earlier prompts.")
    new = [normalized(s) for s in new]
    prior = {normalized(s) for s in prior}
    if len(set(new)) != len(new) or "" in new or "" in prior:
        raise ValueError("Supply distinct, nonempty new prompts and nonempty earlier prompts.")
    prefixes = sorted({normalized(s) for s in prefixes if s.strip()}, key=len, reverse=True)
    result = {"new_prompts": len(new), "earlier_distinct_prompts": len(prior),
              "normalized_exact_matches": sum(s in prior for s in new)}
    for mode, remove in (("whole_prompt", ()), ("without_fixed_header", prefixes)):
        earlier = [shingles(s, remove) for s in prior]
        rows = []
        for slot, text in enumerate(new, 1):
            grams = shingles(text, remove)
            if not grams:
                raise ValueError(f"New prompt {slot} has fewer than five words remaining.")
            intersections = [len(grams & other) for other in earlier]
            jaccard = max(n / (len(grams) + len(other) - n)
                          for n, other in zip(intersections, earlier))
            rows.append({"slot": slot, "distinct_five_word_spans": len(grams),
                         "max_jaccard": round(jaccard, 6),
                         "max_fraction_of_new_spans": round(max(intersections) / len(grams), 6)})
        result[mode] = rows
    return result


def texts(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not all(isinstance(value, str) for value in data):
        raise ValueError(f"{path.name} must contain a JSON array of strings.")
    return data


if __name__ == "__main__":
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument("new", type=Path)
    cmd.add_argument("earlier", type=Path)
    cmd.add_argument("--fixed-headers", type=Path, help="JSON array of standard leading instructions")
    args = cmd.parse_args()
    headers = texts(args.fixed_headers) if args.fixed_headers else ()
    print(json.dumps(compare(texts(args.new), texts(args.earlier), headers), indent=2))
