#!/usr/bin/env python3
"""Regression gates must fail when aggregate quality totals conceal a lost case."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).parent / 'qwen4'))
from compare_quality import compare, records


class QualityPairTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

    def receipt(self, name, items):
        path = Path(self.directory.name) / name
        path.write_text(json.dumps({'results': {'sanity': {'items': items}}}))
        return path

    def test_equal_totals_do_not_hide_changed_failures(self):
        old = self.receipt('old.json', [{'id': 1, 'pass': True}, {'id': 2, 'pass': False}])
        new = self.receipt('new.json', [{'id': 1, 'pass': False}, {'id': 2, 'pass': True}])
        result = compare(old, new)
        self.assertEqual([item['case'] for item in result['regressions']], ['sanity//1'])
        self.assertEqual([item['case'] for item in result['improvements']], ['sanity//2'])

    def test_missing_case_and_new_error_fail(self):
        old = self.receipt('old.json', [{'id': 1, 'pass': True}, {'id': 2, 'pass': True}])
        new = self.receipt('new.json', [{'id': 1, 'pass': True, 'error': 'timeout'}])
        self.assertEqual(len(compare(old, new)['regressions']), 2)

    def test_response_changes_are_separate_from_grade_regressions(self):
        old = self.receipt('old.json', [{'id': 1, 'pass': True, 'content': '42'}])
        new = self.receipt('new.json', [{'id': 1, 'pass': True, 'content': 'The answer is 42.'}])
        result = compare(old, new)
        self.assertEqual(result['regressions'], [])
        self.assertEqual(result['equal_responses'], 0)

    def test_multiturn_transport_error_is_not_hidden_by_the_score(self):
        paths = []
        for name, turns in [('old.json', [{'content': '42'}]), ('new.json', [{'error': 'timeout'}])]:
            path = Path(self.directory.name) / name
            path.write_text(json.dumps({'results': {'multiturn': {'items': [
                {'id': 'recall', 'pass': False, 'turns': turns}]}}}))
            paths.append(path)
        self.assertEqual(len(compare(*paths)['regressions']), 1)

    def test_empty_duplicate_skipped_or_string_grades_are_not_success(self):
        for rows in ([], [{'id': 1, 'skipped': True}], [{'id': 1, 'pass': 'false'}],
                     [{'id': 1, 'pass': True}, {'id': 1, 'pass': True}]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                records(self.receipt('invalid.json', rows))


if __name__ == '__main__':
    unittest.main()
