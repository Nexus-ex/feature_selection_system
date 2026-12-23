"""Tests for Knowledge Base loading, schema integrity, uniqueness, and cycle detection."""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.knowledge_base import KnowledgeBase


class TestKnowledgeBase(unittest.TestCase):
    def setUp(self) -> None:
        self.kb = KnowledgeBase()

    def test_minimum_rule_count_and_zero_validation_errors(self) -> None:
        self.assertGreaterEqual(len(self.kb.rules), 100)
        self.assertEqual(self.kb.validation_errors, [])

    def test_unique_rule_ids_and_valid_ranges(self) -> None:
        ids = [r.rule_id for r in self.kb.rules]
        self.assertEqual(len(ids), len(set(ids)))
        for r in self.kb.rules:
            self.assertGreaterEqual(r.priority, 1)
            self.assertLessEqual(r.priority, 100)
            self.assertGreaterEqual(r.confidence, 0.0)
            self.assertLessEqual(r.confidence, 1.0)
            self.assertTrue(len(r.conditions) >= 1)
            self.assertTrue(len(r.explanation) > 10)

    def test_no_circular_dependencies(self) -> None:
        cycles = self.kb.detect_circular_dependencies()
        self.assertEqual(cycles, [])

    def test_invalid_and_duplicate_rule_rejection(self) -> None:
        ok_dup, _ = self.kb.add_rule(self.kb.rules[0].to_dict())
        self.assertFalse(ok_dup)

        bad_rule = self.kb.rules[0].to_dict()
        bad_rule["rule_id"] = "FS999"
        bad_rule["confidence"] = 1.5
        ok_bad, msg = self.kb.add_rule(bad_rule)
        self.assertFalse(ok_bad)
        self.assertIn("Invalid confidence", msg)

    def test_domain_filtering_and_search(self) -> None:
        domains = self.kb.get_domains()
        for expected in ["filter", "wrapper", "embedded", "classification", "regression", "preprocessing", "edge_case"]:
            self.assertIn(expected, domains)
        mrmr_rules = self.kb.filter_rules(search_text="mrmr")
        self.assertGreaterEqual(len(mrmr_rules), 2)


if __name__ == "__main__":
    unittest.main()
