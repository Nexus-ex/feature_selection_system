"""Goal-driven backward-chaining inference engine with missing-fact inquiry generation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Set

from core.knowledge_base import KnowledgeBase, Rule
from core.rule_engine import RuleEngine


FACT_QUESTIONS: Dict[str, str] = {
    "problem_type": "Is your machine-learning task binary classification, multiclass classification, regression, or unsupervised?",
    "expect_nonlinear": "Do you expect nonlinear relationships or feature interactions between predictors and the target?",
    "compute_budget": "What is your computational budget (low, medium, or high)?",
    "optimization_goal": "Is your primary goal predictive accuracy, interpretability, or a balanced tradeoff?",
    "interpretability_priority": "How important is model/feature interpretability (low, medium, or high)?",
    "redundancy_reduction_required": "Do you specifically want to remove redundant/collinear features?",
    "feature_reduction_mandatory": "Is strict feature count reduction mandatory?",
    "is_time_series": "Are observations time-ordered (requiring TimeSeriesSplit without shuffling)?",
    "has_group_structure": "Do rows belong to repeated groups/entities (requiring GroupKFold)?",
    "auto_select_k": "Should the number of selected features be determined automatically via cross-validation?",
    "has_numerical_features": "Does the dataset contain numerical features?",
    "has_categorical_features": "Does the dataset contain categorical features?",
    "has_negative_values": "Do any numerical features contain negative values?",
    "n_samples": "How many samples (rows) are in the dataset?",
    "n_features": "How many candidate features (columns) are in the dataset?",
}


@dataclass
class BackwardChainingResult:
    """Result of goal-driven backward chaining verification."""

    goal_method: str
    is_supported: bool
    is_rejected: bool
    supporting_rules: List[str] = field(default_factory=list)
    rejecting_rules: List[str] = field(default_factory=list)
    satisfied_conditions: List[str] = field(default_factory=list)
    failed_conditions: List[str] = field(default_factory=list)
    missing_facts: List[str] = field(default_factory=list)
    follow_up_questions: List[str] = field(default_factory=list)
    proof_trace: List[str] = field(default_factory=list)


class BackwardChainingEngine:
    """Verifies whether a target feature-selection method is justified by rules and facts."""

    def __init__(self, kb: KnowledgeBase, max_depth: int = 8) -> None:
        self.kb = kb
        self.max_depth = max_depth

    def verify_method_goal(
        self, goal_method: str, known_facts: Dict[str, Any]
    ) -> BackwardChainingResult:
        """Check whether goal_method is supported, rejected, or needs missing user facts."""
        facts = dict(known_facts)
        supporting_rules: List[str] = []
        rejecting_rules: List[str] = []
        satisfied: List[str] = []
        failed: List[str] = []
        missing: Set[str] = set()
        trace: List[str] = [f"Goal: Verify suitability of '{goal_method}'."]

        # 1. Check rules that explicitly reject this method
        for rule in self.kb.rules:
            rej = rule.conclusion.get("reject_methods") or []
            if goal_method in rej:
                ok, matched_desc, miss = self._prove_rule(rule, facts, set(), 0, trace)
                if ok:
                    rejecting_rules.append(rule.rule_id)
                    trace.append(
                        f"REJECTED by {rule.rule_id} ({rule.rule_name}): {rule.explanation}"
                    )
                else:
                    missing.update(miss)

        # 2. Check rules that recommend this method
        candidate_rules = [
            r for r in self.kb.rules if goal_method in (r.conclusion.get("recommend_methods") or [])
        ]
        if not candidate_rules:
            trace.append(f"No knowledge-base rules explicitly recommend '{goal_method}'.")

        for rule in sorted(candidate_rules, key=lambda r: (-r.priority, r.rule_id)):
            ok, matched_desc, miss = self._prove_rule(rule, facts, set(), 0, trace)
            if ok:
                supporting_rules.append(rule.rule_id)
                satisfied.extend(matched_desc)
                trace.append(f"SUPPORTED by {rule.rule_id} ({rule.rule_name}).")
            else:
                if miss:
                    missing.update(miss)
                    trace.append(
                        f"Rule {rule.rule_id} ({rule.rule_name}) needs missing facts: {sorted(miss)}."
                    )
                else:
                    # Collect failed conditions for transparency
                    for cond in rule.conditions:
                        c_ok, status = RuleEngine.evaluate_condition(cond, facts)
                        if not c_ok and status == "failed":
                            failed.append(
                                f"{rule.rule_id}: {cond['fact']}={facts.get(cond['fact'])} failed ({cond['op']} {cond['value']})"
                            )

        questions = [
            FACT_QUESTIONS.get(f, f"Please provide value for '{f}'.")
            for f in sorted(missing)
        ]

        is_rejected = len(rejecting_rules) > 0
        is_supported = (len(supporting_rules) > 0) and not is_rejected

        return BackwardChainingResult(
            goal_method=goal_method,
            is_supported=is_supported,
            is_rejected=is_rejected,
            supporting_rules=supporting_rules,
            rejecting_rules=rejecting_rules,
            satisfied_conditions=list(dict.fromkeys(satisfied)),
            failed_conditions=list(dict.fromkeys(failed))[:10],
            missing_facts=sorted(missing),
            follow_up_questions=questions,
            proof_trace=trace,
        )

    def _prove_rule(
        self,
        rule: Rule,
        facts: Dict[str, Any],
        visiting: Set[str],
        depth: int,
        trace: List[str],
    ) -> tuple[bool, List[str], Set[str]]:
        """Attempt to prove all conditions of a rule, recursively proving sub-goal facts."""
        if depth > self.max_depth or rule.rule_id in visiting:
            return False, [], set()
        visiting = visiting | {rule.rule_id}

        # Check exclusions
        for excl in rule.excluded_conditions:
            excl_ok, _ = RuleEngine.evaluate_condition(excl, facts)
            if excl_ok:
                return False, [], set()

        matched_desc: List[str] = []
        missing_facts: Set[str] = set()

        for cond in rule.conditions:
            ok, status = RuleEngine.evaluate_condition(cond, facts)
            if ok:
                matched_desc.append(f"{cond['fact']} {cond['op']} {cond['value']}")
                continue

            if status == "missing":
                # Try to derive this fact via another rule
                sub_proved = self._prove_fact(cond["fact"], cond["value"], facts, visiting, depth + 1, trace)
                if sub_proved:
                    ok2, _ = RuleEngine.evaluate_condition(cond, facts)
                    if ok2:
                        matched_desc.append(f"{cond['fact']} {cond['op']} {cond['value']} (derived)")
                        continue
                missing_facts.add(cond["fact"])
                return False, matched_desc, missing_facts
            else:
                return False, matched_desc, missing_facts

        return True, matched_desc, missing_facts

    def _prove_fact(
        self,
        fact_name: str,
        target_value: Any,
        facts: Dict[str, Any],
        visiting: Set[str],
        depth: int,
        trace: List[str],
    ) -> bool:
        """Recursively check if any rule can derive fact_name == target_value."""
        if depth > self.max_depth:
            return False
        for rule in self.kb.rules:
            asserted = rule.conclusion.get("assert_facts") or {}
            if fact_name in asserted and asserted[fact_name] == target_value:
                ok, _, _ = self._prove_rule(rule, facts, visiting, depth + 1, trace)
                if ok:
                    facts[fact_name] = target_value
                    trace.append(f"Derived sub-goal '{fact_name}={target_value}' via {rule.rule_id}.")
                    return True
        return False
