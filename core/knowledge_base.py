"""Knowledge Base loader, validator, and circular dependency detector."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple


VALID_OPERATORS = {"==", "!=", ">", ">=", "<", "<=", "in", "not_in", "contains"}
REQUIRED_RULE_FIELDS = {
    "rule_id",
    "rule_name",
    "domain",
    "conditions",
    "conclusion",
    "priority",
    "confidence",
    "explanation",
    "applicable_constraints",
    "excluded_conditions",
}


@dataclass
class Rule:
    """Structured expert system rule."""

    rule_id: str
    rule_name: str
    domain: str
    conditions: List[Dict[str, Any]]
    conclusion: Dict[str, Any]
    priority: int
    confidence: float
    explanation: str
    applicable_constraints: List[str] = field(default_factory=list)
    excluded_conditions: List[Dict[str, Any]] = field(default_factory=list)
    source_file: str = ""

    @property
    def specificity(self) -> int:
        """Number of conditions + excluded conditions (higher = more specific)."""
        return len(self.conditions) + len(self.excluded_conditions)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "rule_name": self.rule_name,
            "domain": self.domain,
            "conditions": self.conditions,
            "conclusion": self.conclusion,
            "priority": self.priority,
            "confidence": self.confidence,
            "explanation": self.explanation,
            "applicable_constraints": self.applicable_constraints,
            "excluded_conditions": self.excluded_conditions,
            "source_file": self.source_file,
        }


class KnowledgeBase:
    """Manages loading, validating, querying, and auditing JSON rule files."""

    def __init__(self, kb_dir: Optional[str] = None) -> None:
        if kb_dir is None:
            kb_dir = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "..", "knowledge_base")
            )
        self.kb_dir = kb_dir
        self.rules: List[Rule] = []
        self.rules_by_id: Dict[str, Rule] = {}
        self.validation_errors: List[str] = []
        self.load_all()

    def load_all(self) -> None:
        """Load and validate all JSON rule files from kb_dir."""
        self.rules = []
        self.rules_by_id = {}
        self.validation_errors = []

        if not os.path.isdir(self.kb_dir):
            self.validation_errors.append(f"Knowledge base directory not found: {self.kb_dir}")
            return

        for fname in sorted(os.listdir(self.kb_dir)):
            if not fname.endswith(".json"):
                continue
            fpath = os.path.join(self.kb_dir, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as fh:
                    raw_rules = json.load(fh)
            except Exception as exc:
                self.validation_errors.append(f"Failed to parse {fname}: {exc}")
                continue

            if not isinstance(raw_rules, list):
                self.validation_errors.append(f"{fname} must contain a JSON list of rules.")
                continue

            for idx, item in enumerate(raw_rules):
                rule, err = self.validate_rule_dict(item, source_file=fname)
                if err:
                    self.validation_errors.append(f"{fname}[{idx}]: {err}")
                    continue
                assert rule is not None
                if rule.rule_id in self.rules_by_id:
                    self.validation_errors.append(
                        f"Duplicate rule_id '{rule.rule_id}' in {fname} (already defined in {self.rules_by_id[rule.rule_id].source_file})."
                    )
                    continue
                self.rules.append(rule)
                self.rules_by_id[rule.rule_id] = rule

    @staticmethod
    def validate_rule_dict(
        item: Any, source_file: str = ""
    ) -> Tuple[Optional[Rule], Optional[str]]:
        """Validate a single rule dictionary and return (Rule, None) or (None, error_message)."""
        if not isinstance(item, dict):
            return None, "Rule must be a JSON object."

        missing = REQUIRED_RULE_FIELDS - set(item.keys())
        if missing:
            return None, f"Missing required fields: {sorted(missing)}"

        priority = item["priority"]
        if not isinstance(priority, int) or not (1 <= priority <= 100):
            return None, f"Invalid priority '{priority}' (must be int in [1, 100])."

        confidence = item["confidence"]
        if not isinstance(confidence, (int, float)) or not (0.0 <= float(confidence) <= 1.0):
            return None, f"Invalid confidence '{confidence}' (must be float in [0.0, 1.0])."

        if not isinstance(item["conditions"], list) or len(item["conditions"]) == 0:
            return None, "Rule must contain at least one condition."

        for cond in item["conditions"] + list(item.get("excluded_conditions") or []):
            if not isinstance(cond, dict) or not {"fact", "op", "value"}.issubset(cond.keys()):
                return None, f"Malformed condition: {cond}"
            if cond["op"] not in VALID_OPERATORS:
                return None, f"Unsupported operator '{cond['op']}' in condition {cond}."

        conclusion = item["conclusion"]
        if not isinstance(conclusion, dict):
            return None, "Conclusion must be a dictionary."

        rule = Rule(
            rule_id=str(item["rule_id"]),
            rule_name=str(item["rule_name"]),
            domain=str(item["domain"]),
            conditions=list(item["conditions"]),
            conclusion=dict(conclusion),
            priority=int(priority),
            confidence=float(confidence),
            explanation=str(item["explanation"]),
            applicable_constraints=list(item.get("applicable_constraints") or []),
            excluded_conditions=list(item.get("excluded_conditions") or []),
            source_file=source_file,
        )
        return rule, None

    def add_rule(self, rule_dict: Dict[str, Any]) -> Tuple[bool, str]:
        """Validate and add a rule at runtime (rejects duplicates and invalid rules)."""
        rule, err = self.validate_rule_dict(rule_dict, source_file="runtime")
        if err or rule is None:
            return False, err or "Invalid rule."
        if rule.rule_id in self.rules_by_id:
            return False, f"Duplicate rule_id '{rule.rule_id}'."
        self.rules.append(rule)
        self.rules_by_id[rule.rule_id] = rule
        return True, f"Rule {rule.rule_id} added."

    def detect_circular_dependencies(self) -> List[List[str]]:
        """Detect cycles in the fact-production dependency graph across rules."""
        graph: Dict[str, Set[str]] = {}
        for rule in self.rules:
            produced = list((rule.conclusion.get("assert_facts") or {}).keys())
            consumed = [c["fact"] for c in rule.conditions]
            for src in consumed:
                graph.setdefault(src, set()).update(produced)

        cycles: List[List[str]] = []
        visited: Set[str] = set()
        rec_stack: List[str] = []
        rec_set: Set[str] = set()

        def dfs(node: str) -> None:
            visited.add(node)
            rec_stack.append(node)
            rec_set.add(node)
            for neighbor in graph.get(node, set()):
                if neighbor not in visited:
                    dfs(neighbor)
                elif neighbor in rec_set:
                    idx = rec_stack.index(neighbor)
                    cycles.append(rec_stack[idx:] + [neighbor])
            rec_stack.pop()
            rec_set.remove(node)

        for node in list(graph.keys()):
            if node not in visited:
                dfs(node)
        return cycles

    def filter_rules(
        self,
        domain: Optional[str] = None,
        search_text: Optional[str] = None,
        min_priority: int = 1,
    ) -> List[Rule]:
        """Filter loaded rules by domain, keyword, and minimum priority."""
        results = self.rules
        if domain and domain != "all":
            results = [r for r in results if r.domain == domain]
        if min_priority > 1:
            results = [r for r in results if r.priority >= min_priority]
        if search_text:
            q = search_text.lower()
            results = [
                r
                for r in results
                if q in r.rule_id.lower()
                or q in r.rule_name.lower()
                or q in r.explanation.lower()
                or q in json.dumps(r.conclusion).lower()
            ]
        return results

    def get_domains(self) -> List[str]:
        return sorted({r.domain for r in self.rules})
