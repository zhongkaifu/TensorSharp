"""Unit tests of the long-context task generator and its grading (no model)."""
import hashlib
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from suites import longctx  # noqa: E402


class LongContextTests(unittest.TestCase):
    def test_documents_are_pinned(self):
        # The same bytes on every machine and Python version.
        for lang, want in (("en", "e729507c341f3b2c"), ("zh", "2e7403bd3a218ab9")):
            text, questions = longctx.build_document(8000, lang, 30000, 4)
            self.assertEqual(hashlib.sha256((text + repr([q["expected"] for q in questions])).encode()).hexdigest()[:16], want)

    def test_every_fact_is_in_the_document_and_answers_follow(self):
        for lang in ("en", "zh"):
            for items in (2, 4, 6):
                facts, questions = longctx.build_items("t", lang, items)
                text, with_depths = longctx.build_document("t", lang, 40000, items)
                for _, fact in facts:
                    self.assertEqual(text.count(fact), 1, fact)
                self.assertEqual(len(questions), 3 * items)
                self.assertEqual([q["kind"] for q in questions].count("multihop"), items)
                for q in with_depths:
                    self.assertTrue(all(0 <= d <= 1 for d in q["actual_depths"]))
                    if q["kind"] == "retrieval":
                        self.assertEqual(text.count(q["expected"]), 1)
                    if q["kind"] == "aggregation" and q["form"] == "sum":
                        vendor = re.search(r"from (.+?)\? Answer|^(.+?)开具的所有", q["question"])
                        name = vendor.group(1) or vendor.group(2)
                        amounts = [int(m) for line in text.split("\n\n") if name in line
                                   for m in re.findall(r"(\d+)(?: dollars|元)", line)]
                        self.assertEqual(sum(amounts), q["expected"])
                        self.assertEqual(len(amounts), 5)
                    if q["kind"] == "aggregation" and q["form"] == "count":
                        city = re.search(r"shipments to (.+?) does|发往(.+?)的货物", q["question"])
                        name = city.group(1) or city.group(2)
                        marker = f"left for {name} on day" if lang == "en" else f"发往{name}。"
                        self.assertEqual(text.count(marker), q["expected"])

    def test_retrieval_depths_are_spread(self):
        _, questions = longctx.build_items("spread", "en", 4)
        depths = sorted(q["depths"][0] for q in questions if q["kind"] == "retrieval")
        self.assertLess(depths[0], 0.3)
        self.assertGreater(depths[-1], 0.7)

    def test_grading(self):
        _, questions = longctx.build_items("g", "en", 4)
        retrieval = [q for q in questions if q["kind"] == "retrieval"]
        q = retrieval[0]
        self.assertTrue(longctx.grade(q, f"The code is {q['expected']}.", "en")[0])
        self.assertFalse(longctx.grade(q, f"{q['expected']} or {retrieval[1]['expected']}", "en")[0])   # a list of candidates
        self.assertFalse(longctx.grade(q, "I could not find it.", "en")[0])
        self.assertFalse(longctx.grade(q, q["expected"][:-1], "en")[0])
        hop = next(q for q in questions if q["kind"] == "multihop" and q["hops"] == 3)
        self.assertTrue(longctx.grade(hop, f"**{hop['expected']}**", "en")[0])
        self.assertFalse(longctx.grade(hop, "Nowhere", "en")[0])
        total = next(q for q in questions if q["kind"] == "aggregation" and q["form"] == "sum")
        self.assertTrue(longctx.grade(total, f"{total['expected']:,} dollars", "en")[0])
        self.assertFalse(longctx.grade(total, str(total["expected"] + 10), "en")[0])
        _, zh = longctx.build_items("g", "zh", 4)
        hop = next(q for q in zh if q["kind"] == "multihop" and q["hops"] == 2)
        self.assertTrue(longctx.grade(hop, f"是{hop['expected']}。", "zh")[0])
        count = next(q for q in zh if q["kind"] == "aggregation" and q["form"] == "count")
        self.assertTrue(longctx.grade(count, f"一共{count['expected']}批", "zh")[0])

    def test_conversation_plan(self):
        for turns in (5, 18):
            text, plan = longctx.conversation_plan("en", 20000, turns)
            self.assertEqual(len(plan), turns)
            self.assertEqual(len({q["question"] for q in plan}), turns)       # no question twice
            self.assertEqual([q["kind"] for q in plan[:3]], ["retrieval", "multihop", "aggregation"])
        with self.assertRaises(ValueError):
            longctx.build_items("x", "en", 9)


if __name__ == "__main__":
    unittest.main()
