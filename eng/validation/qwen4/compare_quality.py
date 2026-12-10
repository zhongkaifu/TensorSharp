#!/usr/bin/env python3
"""Compare each graded quality_eval.py case; aggregate totals can hide regressions."""
import argparse
import json
from pathlib import Path

GRADE_FIELDS = {
    'sanity': ('pass',),
    'gsm8k': ('correct',),
    'json': ('parsed_ok', 'schema_ok', 'content_ok'),
    'tools': ('called', 'name_ok', 'args_parse_ok', 'args_ok'),
    'multiturn': ('pass',),
    'niah': ('pass',),
}


def response(item):
    """Ignore generated tool-call IDs while retaining the observable response."""
    usage = item.get('usage') or {}
    return {
        'content': item.get('content'),
        'reasoning': item.get('reasoning'),
        'finish_reason': item.get('finish_reason'),
        'tool_calls': [call.get('function') for call in item.get('tool_calls', [])],
        'prompt_tokens': usage.get('prompt_tokens'),
        'completion_tokens': usage.get('completion_tokens'),
    }


def records(path):
    data = json.loads(Path(path).read_text())
    result = {}
    for suite, values in data['results'].items():
        fields = GRADE_FIELDS[suite]
        versions = values.items() if suite == 'gsm8k' else [('', values)]
        for version, rows in versions:
            items = rows.get('items', [])
            if not items:
                raise ValueError(f'No graded cases for {suite}/{version}')
            for item in items:
                identity = item.get('id', item.get('idx'))
                if identity is None and 'length' in item and 'depth' in item:
                    identity = (item['length'], item['depth'])
                if identity is None:
                    raise ValueError(f'Missing case identity in {suite}/{version}')
                key = f'{suite}/{version}/{identity}'
                if key in result:
                    raise ValueError('Duplicate case ' + key)
                if not all(type(item.get(field)) is bool for field in fields):
                    raise ValueError('Missing or non-boolean grade ' + key)
                result[key] = {
                    'grades': {field: item[field] for field in fields},
                    'error': item.get('error') or next((turn['error'] for turn in item.get('turns', [])
                                                       if turn.get('error')), None),
                    'response': [response(turn) for turn in item['turns']]
                    if suite == 'multiturn' else response(item),
                }
    if not result:
        raise ValueError('No graded cases in ' + str(path))
    return result


def compare(baseline, candidate):
    before, after = records(baseline), records(candidate)
    changes = []
    for key in sorted(before.keys() | after.keys()):
        if key not in before or key not in after:
            changes.append({'case': key, 'kind': 'coverage_changed',
                            'baseline': key in before, 'candidate': key in after})
            continue
        old, new = before[key], after[key]
        changes.append({
            'case': key,
            'kind': 'paired',
            'regressed': [field for field, passed in old['grades'].items()
                          if passed and not new['grades'][field]],
            'improved': [field for field, passed in old['grades'].items()
                         if not passed and new['grades'][field]],
            'grades_equal': old['grades'] == new['grades'],
            'response_equal': old['response'] == new['response'],
            'candidate_error': new['error'],
        })
    return {
        'baseline': str(baseline), 'candidate': str(candidate),
        'baseline_cases': len(before), 'candidate_cases': len(after),
        'regressions': [item for item in changes if item['kind'] != 'paired'
                        or item['regressed'] or item['candidate_error']],
        'improvements': [item for item in changes if item.get('improved')],
        'equal_responses': sum(item.get('response_equal', False) for item in changes),
        'cases': changes,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = compare(args.baseline, args.candidate)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: value for key, value in result.items() if key != 'cases'}, indent=2))
    return int(bool(result['regressions']))


if __name__ == '__main__':
    raise SystemExit(main())
