"""Forward-chaining inference engine with loop prevention and full trace logging."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Set

from core.knowledge_base import KnowledgeBase, Rule
from core.rule_engine import RuleEngine


@dataclass
class FiredRuleRecord:
    """Audit record for a single fired rule."""

    rule_id: str
    rule_name: str
    domain: str
    iteration: int
    priority: int
    confidence: float
    specificity: int
    matched_conditions: List[str]
    asserted_facts: Dict[str, Any]
    recommended_methods: List[str]
    penalized_methods: List[str]
    rejected_methods: List[str]
    advice: str
    explanation: str


@dataclass
class ForwardChainingResult:
    """Complete output of a forward-chaining inference pass."""

    initial_facts: Dict[str, Any]
    final_facts: Dict[str, Any]
    derived_facts: Dict[str, Any]
    fired_rules: List[FiredRuleRecord] = field(default_factory=list)
    recommended_methods: Dict[str, List[FiredRuleRecord]] = field(default_factory=dict)
    penalized_methods: Dict[str, List[FiredRuleRecord]] = field(default_factory=dict)
    rejected_methods: Dict[str, List[FiredRuleRecord]] = field(default_factory=dict)
    advice_list: List[Dict[str, Any]] = field(default_factory=list)
    iterations_run: int = 0
    iteration_limit_reached: bool = False


class ForwardChainingEngine:
    """Data-driven forward-chaining engine with priority/specificity/confidence conflict resolution."""

    def __init__(self, kb: KnowledgeBase, max_iterations: int = 25) -> None:
        self.kb = kb
        self.max_iterations = max_iterations

    def run(self, initial_facts: Dict[str, Any]) -> ForwardChainingResult:
        facts = dict(initial_facts)
        derived: Dict[str, Any] = {}
        fired_rule_ids: Set[str] = set()
        fired_records: List[FiredRuleRecord] = []
        rec_map: Dict[str, List[FiredRuleRecord]] = {}
        pen_map: Dict[str, List[FiredRuleRecord]] = {}
        rej_map: Dict[str, List[FiredRuleRecord]] = {}
        advice_list: List[Dict[str, Any]] = []

        iterations = 0
        limit_reached = False

        # Sort candidate rules deterministically by priority desc, specificity desc, confidence desc, rule_id asc
        ordered_rules: List[Rule] = sorted(
            self.kb.rules,
            key=lambda r: (-r.priority, -r.specificity, -r.confidence, r.rule_id),
        )

        while iterations < self.max_iterations:
            iterations += 1
            new_facts_produced = False
            any_rule_fired_this_pass = False

            for rule in ordered_rules:
                if rule.rule_id in fired_rule_ids:
                    continue

                matched, matched_conds, _ = RuleEngine.evaluate_rule(rule, facts)
                if not matched:
                    continue

                fired_rule_ids.add(rule.rule_id)
                any_rule_fired_this_pass = True

                conc = rule.conclusion
                asserted = dict(conc.get("assert_facts") or {})
                for k, v in asserted.items():
                    if k not in facts or facts[k] != v:
                        facts[k] = v
                        derived[k] = v
                        new_facts_produced = True

                rec_methods = list(conc.get("recommend_methods") or [])
                pen_methods = list(conc.get("penalize_methods") or [])
                rej_methods = list(conc.get("reject_methods") or [])
                advice = str(conc.get("advice") or "")

                record = FiredRuleRecord(
                    rule_id=rule.rule_id,
                    rule_name=rule.rule_name,
                    domain=rule.domain,
                    iteration=iterations,
                    priority=rule.priority,
                    confidence=rule.confidence,
                    specificity=rule.specificity,
                    matched_conditions=matched_conds,
                    asserted_facts=asserted,
                    recommended_methods=rec_methods,
                    penalized_methods=pen_methods,
                    rejected_methods=rej_methods,
                    advice=advice,
                    explanation=rule.explanation,
                )
                fired_records.append(record)

                for m in rec_methods:
                    rec_map.setdefault(m, []).append(record)
                for m in pen_methods:
                    pen_map.setdefault(m, []).append(record)
                for m in rej_methods:
                    rej_map.setdefault(m, []).append(record)
                if advice:
                    advice_list.append(
                        {
                            "rule_id": rule.rule_id,
                            "domain": rule.domain,
                            "priority": rule.priority,
                            "advice": advice,
                        }
                    )

            if not new_facts_produced or not any_rule_fired_this_pass:
                break
        else:
            limit_reached = True

        return ForwardChainingResult(
            initial_facts=dict(initial_facts),
            final_facts=facts,
            derived_facts=derived,
            fired_rules=fired_records,
            recommended_methods=rec_map,
            penalized_methods=pen_map,
            rejected_methods=rej_map,
            advice_list=advice_list,
            iterations_run=iterations,
            iteration_limit_reached=limit_reached,
        )
