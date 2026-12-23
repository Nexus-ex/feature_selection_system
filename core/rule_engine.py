"""Condition evaluation utilities for the expert system rule engine."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

from core.knowledge_base import Rule


class RuleEngine:
    """Evaluates rule conditions and exclusions safely against a fact dictionary."""

    @staticmethod
    def evaluate_condition(condition: Dict[str, Any], facts: Dict[str, Any]) -> Tuple[bool, str]:
        """Evaluate a single condition against facts. Returns (matched, status)."""
        fact_name = condition["fact"]
        op = condition["op"]
        expected = condition["value"]

        if fact_name not in facts or facts[fact_name] is None:
            return False, "missing"

        actual = facts[fact_name]
        try:
            if op == "==":
                matched = actual == expected
            elif op == "!=":
                matched = actual != expected
            elif op == ">":
                matched = actual > expected
            elif op == ">=":
                matched = actual >= expected
            elif op == "<":
                matched = actual < expected
            elif op == "<=":
                matched = actual <= expected
            elif op == "in":
                matched = actual in expected
            elif op == "not_in":
                matched = actual not in expected
            elif op == "contains":
                matched = expected in actual
            else:
                return False, "invalid_op"
        except TypeError:
            return False, "type_mismatch"

        return bool(matched), "matched" if matched else "failed"

    @classmethod
    def evaluate_rule(
        cls, rule: Rule, facts: Dict[str, Any]
    ) -> Tuple[bool, List[str], List[str]]:
        """
        Evaluate a rule against facts.
        Returns (is_triggered, matched_descriptions, missing_facts).
        """
        # Check excluded conditions first: if ANY exclusion holds, rule cannot fire
        for excl in rule.excluded_conditions:
            excl_matched, _ = cls.evaluate_condition(excl, facts)
            if excl_matched:
                return False, [], []

        matched_descriptions: List[str] = []
        missing_facts: List[str] = []
        all_matched = True

        for cond in rule.conditions:
            ok, status = cls.evaluate_condition(cond, facts)
            if ok:
                matched_descriptions.append(
                    f"{cond['fact']} ({facts.get(cond['fact'])}) {cond['op']} {cond['value']}"
                )
            else:
                all_matched = False
                if status == "missing":
                    missing_facts.append(cond["fact"])

        return all_matched, matched_descriptions, missing_facts
