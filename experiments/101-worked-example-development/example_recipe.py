"""Build the public single-call function payload used for the base and adapter in 101."""
import argparse
import json
import sys

SOURCE_ONLY = "\n\nReturn only the complete source code. Omit explanations, Markdown fences, examples, and tests."

EXAMPLES = {
    "python": """def lamp_trace(request):
    on = False
    result = []
    for pulse in request["pulses"]:
        if pulse == 17:
            on = not on
        result.append(int(on))
    return result""",
    "javascript": """function lampTrace(request) {
    let on = false;
    const result = [];
    for (const pulse of request.pulses) {
        if (pulse === 17) on = !on;
        result.push(Number(on));
    }
    return result;
}""",
    "cpp": """#include <vector>
std::vector<int> lamp_trace(const std::vector<int>& pulses) {
    bool on = false;
    std::vector<int> result;
    for (int pulse : pulses) {
        if (pulse == 17) on = !on;
        result.push_back(on ? 1 : 0);
    }
    return result;
}""",
}


def from_source_only(text, language):
    if language not in EXAMPLES or not text.endswith(SOURCE_ONLY) or not text[:-len(SOURCE_ONLY)].strip():
        raise ValueError("Provide a supported language and a complete source-only request")
    input_form = ("The argument is a vector called pulses." if language == "cpp"
                  else "The argument is an object with a field called pulses.")
    return (
        "Here is a separate worked example. Follow the target specification for the task below.\n"
        "Example task: Start with a lamp off. Toggle it whenever a pulse equals 17. "
        "After each pulse append the current state as 0 or 1. " + input_form +
        " For pulses [17, 4, 17] return [1, 1, 0]. For empty pulses return [].\n"
        "Example answer:\n" + EXAMPLES[language] + "\n\nTarget task:\n" + text
    )


def payload(specification, language):
    return {"operation": "generate", "messages": [
        {"role": "user", "content": from_source_only(specification + SOURCE_ONLY, language)}
    ], "max_input_tokens": 8192, "max_new_tokens": 512}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("language", choices=sorted(EXAMPLES))
    args = parser.parse_args()
    print(json.dumps(payload(sys.stdin.read(), args.language), ensure_ascii=False))
