"""Build either registered single-turn function request, or send it to a local model socket."""
import argparse
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent


def function_request(prompt, condition, design):
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError('A nonempty function specification is required')
    if condition not in ('original', 'code_only'):
        raise ValueError('Unknown function response format')
    return {
        'operation': 'generate',
        'messages': [{'role': 'user', 'content': prompt + design['conditions'][condition]}],
        'max_input_tokens': design['max_input_tokens'],
        'max_new_tokens': design['max_output_tokens'],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('condition', choices=('original', 'code_only'))
    parser.add_argument('--socket', type=Path, help='Unix socket of a running one-gpu-lm backend')
    parser.add_argument('--journal', type=Path, help='Request journal belonging to that backend')
    parser.add_argument('--run-id', help='Unique name for this request, used for timeout recovery')
    args = parser.parse_args()
    send_options = (args.socket is not None, args.journal is not None, bool(args.run_id))
    if any(send_options) and not all(send_options):
        parser.error('Sending a request requires --socket, --journal and --run-id together')
    try:
        payload = function_request(sys.stdin.read(), args.condition, json.loads((ROOT / 'design.json').read_bytes()))
    except ValueError as error:
        parser.error(str(error))
    if args.socket is None:
        print(json.dumps(payload, ensure_ascii=False))
        return
    sys.path.insert(0, str(ROOT.parents[1]))
    from one_gpu_lm.serving.receipt_client import generate_once

    response, _ = generate_once(args.socket, args.journal, args.run_id, 1, payload, 180, 180)
    print(response['text'])


if __name__ == '__main__':
    main()
