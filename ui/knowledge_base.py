"""Knowledge Base Explorer UI view."""

from __future__ import annotations

import json
import pandas as pd
import streamlit as st

from core.knowledge_base import KnowledgeBase


def render_knowledge_base_explorer(kb: KnowledgeBase) -> None:
    """Display, filter, and audit all expert rules in the knowledge base."""
    st.header("Knowledge Base Explorer")

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Rules Loaded", len(kb.rules))
    c2.metric("Domains Covered", len(kb.get_domains()))
    cycles = kb.detect_circular_dependencies()
    c3.metric("Circular Dependencies", len(cycles))

    if kb.validation_errors:
        st.error(f"Validation issues found: {kb.validation_errors}")
    else:
        st.success("All knowledge-base rules passed schema, priority, confidence, and uniqueness validation.")

    col_f1, col_f2, col_f3 = st.columns([2, 2, 1])
    domain = col_f1.selectbox("Filter by Domain", ["all"] + kb.get_domains())
    search_text = col_f2.text_input("Search Rule ID, Name, Method, or Explanation", "")
    min_prio = col_f3.slider("Min Priority", 1, 100, 1)

    filtered = kb.filter_rules(domain=domain, search_text=search_text, min_priority=min_prio)
    st.caption(f"Showing {len(filtered)} of {len(kb.rules)} rules.")

    rows = [
        {
            "Rule ID": r.rule_id,
            "Name": r.rule_name,
            "Domain": r.domain,
            "Priority": r.priority,
            "Confidence": r.confidence,
            "Conditions": " AND ".join(f"{c['fact']} {c['op']} {c['value']}" for c in r.conditions),
            "Recommends": ", ".join(r.conclusion.get("recommend_methods") or []),
            "Rejects": ", ".join(r.conclusion.get("reject_methods") or []),
            "Explanation": r.explanation,
        }
        for r in filtered
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
