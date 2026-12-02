"""Record the actual failures of an already-admitted module inside its native sandbox."""
import ast
import doctest
import json
import math
from pathlib import Path
import sys
import traceback


def classify(example, output, unexpected=False):
    expected = (example.exc_msg or example.want).strip()
    actual = output.strip()
    if unexpected:
        return 'unexpected_exception', expected, actual
    if example.exc_msg:
        # Doctest includes the traceback for an exception-message mismatch.
        # A printed value does not generate that traceback.
        if not actual.startswith('Traceback (most recent call last):'):
            return 'expected_exception_missing', expected, actual
        actual = actual.splitlines()[-1]
        expected_type, _, expected_message = expected.partition(':')
        actual_type, _, actual_message = actual.partition(':')
        if expected_type != actual_type:
            return 'different_exception_type', expected, actual
        if expected_message + '.' == actual_message or actual_message + '.' == expected_message:
            return 'exception_terminal_period_only', expected, actual
        return 'other_exception_message', expected, actual
    try:
        a, b = ast.literal_eval(expected), ast.literal_eval(actual)
    except (ValueError, SyntaxError, TypeError):
        pass
    else:
        if (type(a) in (float, int) and type(b) in (float, int)
                and math.isfinite(a) and math.isfinite(b) and a == b):
            return 'equal_number_different_display', expected, actual
    return 'different_output', expected, actual


class Recorder(doctest.DocTestRunner):
    def __init__(self):
        super().__init__()
        self.misses = []

    def record(self, test, example, output, unexpected=False):
        kind, expected, actual = classify(example, output, unexpected)
        self.misses.append({'case': test.examples.index(example) + 1, 'kind': kind,
                            'call': example.source, 'expected': expected, 'actual': actual})

    def report_failure(self, out, test, example, got):
        self.record(test, example, got)

    def report_unexpected_exception(self, out, test, example, exc_info):
        self.record(test, example, ''.join(traceback.format_exception_only(*exc_info[:2])), True)


def main():
    sys.path.insert(0, '/work')
    import candidate
    suite = doctest.DocTestParser().get_doctest(Path('suite.txt').read_text(),
                                               vars(candidate), 'native', 'upstream', 0)
    runner = Recorder()
    result = runner.run(suite, out=lambda _: None)
    assert len(runner.misses) == result.failed
    print(json.dumps({'tested': result.attempted, 'failed': result.failed, 'mismatches': runner.misses}))


if __name__ == '__main__':
    main()
