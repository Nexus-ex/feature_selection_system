"""Unified Inference Engine combining forward chaining, backward chaining, and conflict resolution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

from core.backward_chaining import BackwardChainingEngine, BackwardChainingResult
from core.forward_chaining import FiredRuleRecord, ForwardChainingEngine, ForwardChainingResult
from core.knowledge_base import KnowledgeBase


@dataclass
class ConflictRecord:
    """Documents a resolved conflict between rules recommending and rejecting/penalizing a method."""

    method_id: str
    conflict_type: str  # "recommend_vs_reject" or "recommend_vs_penalize"
    recommending_rules: List[str]
    opposing_rules: List[str]
    resolution: str
    explanation: str


@dataclass
class InferenceResult:
    """Combined output of forward chaining and conflict resolution."""

    forward_result: ForwardChainingResult
    conflicts: List[ConflictRecord] = field(default_factory=list)
    resolved_recommendations: List[str] = field(default_factory=list)
    hard_rejected_methods: Dict[str, List[str]] = field(default_factory=dict)
    penalized_methods: Dict[str, List[str]] = field(default_factory=dict)
    no_rules_matched: bool = False


class InferenceEngine:
    """Coordinates forward chaining, backward chaining, and deterministic conflict resolution."""

    def __init__(self, kb: KnowledgeBase, max_iterations: int = 25) -> None:
        self.kb = kb
        self.forward_engine = ForwardChainingEngine(kb, max_iterations=max_iterations)
        self.backward_engine = BackwardChainingEngine(kb)

    def infer(self, facts: Dict[str, Any]) -> InferenceResult:
        """Run forward chaining and resolve any conflicts among matched rules."""
        fwd = self.forward_engine.run(facts)
        conflicts: List[ConflictRecord] = []
        hard_rejected: Dict[str, List[str]] = {}
        penalized: Dict[str, List[str]] = {}

        for m, records in fwd.rejected_methods.items():
            hard_rejected[m] = [f"{r.rule_id}: {r.explanation}" for r in records]

        for m, records in fwd.penalized_methods.items():
            penalized[m] = [f"{r.rule_id}: {r.explanation}" for r in records]

        resolved: List[str] = []
        all_recommended = set(fwd.recommended_methods.keys())

        for m in sorted(all_recommended):
            rec_records = fwd.recommended_methods[m]
            rec_ids = [r.rule_id for r in rec_records]

            if m in fwd.rejected_methods:
                rej_records = fwd.rejected_methods[m]
                rej_ids = [r.rule_id for r in rej_records]
                max_rej_prio = max(r.priority for r in rej_records)
                max_rec_prio = max(r.priority for r in rec_records)
                # Hard rejection constraints take precedence when rejection priority >= recommendation priority
                if max_rej_prio >= max_rec_prio:
                    resolution = "rejected"
                    explanation = (
                        f"Method '{m}' was recommended by {rec_ids} (max priority {max_rec_prio}) "
                        f"but rejected by higher/equal priority constraint rules {rej_ids} (max priority {max_rej_prio}). "
                        f"Hard constraint overrides recommendation."
                    )
                else:
                    resolution = "recommended_with_caution"
                    resolved.append(m)
                    explanation = (
                        f"Method '{m}' was recommended by {rec_ids} (max priority {max_rec_prio}) over lower-priority "
                        f"rejection {rej_ids} (max priority {max_rej_prio}), flagged with caution."
                    )
                conflicts.append(
                    ConflictRecord(
                        method_id=m,
                        conflict_type="recommend_vs_reject",
                        recommending_rules=rec_ids,
                        opposing_rules=rej_ids,
                        resolution=resolution,
                        explanation=explanation,
                    )
                )
            elif m in fwd.penalized_methods:
                pen_records = fwd.penalized_methods[m]
                pen_ids = [r.rule_id for r in pen_records]
                resolved.append(m)
                conflicts.append(
                    ConflictRecord(
                        method_id=m,
                        conflict_type="recommend_vs_penalize",
                        recommending_rules=rec_ids,
                        opposing_rules=pen_ids,
                        resolution="recommended_with_penalty",
                        explanation=(
                            f"Method '{m}' is supported by {rec_ids} but penalized by {pen_ids}; "
                            f"kept as a candidate with reduced suitability score."
                        ),
                    )
                )
            else:
                resolved.append(m)

        return InferenceResult(
            forward_result=fwd,
            conflicts=conflicts,
            resolved_recommendations=resolved,
            hard_rejected_methods=hard_rejected,
            penalized_methods=penalized,
            no_rules_matched=len(fwd.fired_rules) == 0,
        )

    def verify_goal(self, goal_method: str, facts: Dict[str, Any]) -> BackwardChainingResult:
        """Run backward chaining to verify a specific target method."""
        return self.backward_engine.verify_method_goal(goal_method, facts)
