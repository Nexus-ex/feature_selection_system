"""Report Generator and Export UI view (CSV, JSON, HTML, PDF)."""

from __future__ import annotations

import html
import io
import json
from typing import Any, Dict, Optional

import pandas as pd

from core.dataset_analyzer import DatasetProfile
from core.evaluation import EvaluationComparison
from core.feature_selector import FeatureSelectionRunResult
from core.inference_engine import InferenceResult
from core.recommendation_engine import RecommendationBundle


def build_recommendation_json(
    profile: DatasetProfile,
    inf_result: InferenceResult,
    rec_bundle: RecommendationBundle,
    sel_result: Optional[FeatureSelectionRunResult] = None,
    eval_comp: Optional[EvaluationComparison] = None,
) -> str:
    """Serialize recommendations, inference trace, and evaluation summary to JSON."""
    payload: Dict[str, Any] = {
        "dataset_summary": {
            "n_rows": profile.n_rows,
            "n_cols": profile.n_cols,
            "n_features": profile.n_features,
            "problem_type": profile.problem_type,
            "target_column": profile.target_column,
            "missing_pct": round(profile.missing_pct, 3),
            "n_duplicate_rows": profile.n_duplicate_rows,
            "imbalance_ratio": round(profile.imbalance_ratio, 3),
        },
        "score_disclaimer": rec_bundle.score_disclaimer,
        "normalized_weights": rec_bundle.normalized_weights,
        "ranked_recommendations": [
            {
                "method_id": r.method_id,
                "display_name": r.display_name,
                "category": r.category,
                "suitability_score": r.suitability_score,
                "component_scores": r.component_scores,
                "supporting_rules": r.fired_supporting_rules,
                "penalizing_rules": r.fired_penalizing_rules,
            }
            for r in rec_bundle.ranked_methods
        ],
        "rejected_methods": [
            {"method_id": r.method_id, "reasons": r.rejection_reasons}
            for r in rec_bundle.rejected_methods
        ],
        "fired_rules_count": len(inf_result.forward_result.fired_rules),
    }
    if sel_result is not None:
        payload["selection_result"] = {
            "method_id": sel_result.method_id,
            "method_name": sel_result.method_name,
            "selected_features": sel_result.selected_features,
            "reduction_pct": sel_result.reduction_pct,
            "runtime_seconds": sel_result.runtime_seconds,
        }
    if eval_comp is not None:
        payload["evaluation"] = {
            "cv_strategy": eval_comp.cv_strategy,
            "baseline_metrics": eval_comp.baseline_metrics,
            "selected_metrics": eval_comp.selected_metrics,
            "metric_deltas": eval_comp.metric_deltas,
            "cv_baseline_mean": eval_comp.cv_baseline_mean,
            "cv_selected_mean": eval_comp.cv_selected_mean,
        }
    return json.dumps(payload, indent=2)


def build_html_report(
    profile: DatasetProfile,
    inf_result: InferenceResult,
    rec_bundle: RecommendationBundle,
    sel_result: Optional[FeatureSelectionRunResult] = None,
    eval_comp: Optional[EvaluationComparison] = None,
) -> str:
    """Build a clean, standalone HTML analysis report."""
    top_rows = "".join(
        f"<tr><td>{i}</td><td>{html.escape(r.display_name)}</td><td>{html.escape(r.category)}</td>"
        f"<td>{r.suitability_score:.1f}</td><td>{html.escape(', '.join(r.fired_supporting_rules) or '—')}</td></tr>"
        for i, r in enumerate(rec_bundle.ranked_methods[:10], start=1)
    )
    sel_html = ""
    if sel_result is not None:
        feat_rows = "".join(
            f"<tr><td>{int(row['Rank'])}</td><td>{html.escape(str(row['Feature']))}</td>"
            f"<td>{row['Score']:.6f}</td><td>{html.escape(str(row['Status']))}</td></tr>"
            for _, row in sel_result.ranking_table.iterrows()
        )
        sel_html = f"""
        <h2>Feature Selection Results ({html.escape(sel_result.method_name)})</h2>
        <p>Selected {sel_result.n_selected_features} of {sel_result.n_original_features} features
        ({sel_result.reduction_pct:.1f}% reduction) in {sel_result.runtime_seconds:.4f}s.</p>
        <table><thead><tr><th>Rank</th><th>Feature</th><th>Score</th><th>Status</th></tr></thead>
        <tbody>{feat_rows}</tbody></table>
        """

    eval_html = ""
    if eval_comp is not None:
        m_rows = "".join(
            f"<tr><td>{html.escape(k.upper())}</td><td>{v}</td>"
            f"<td>{eval_comp.selected_metrics.get(k)}</td><td>{eval_comp.metric_deltas.get(k, 0.0):+.5f}</td></tr>"
            for k, v in eval_comp.baseline_metrics.items()
        )
        eval_html = f"""
        <h2>Leakage-Free Model Evaluation ({html.escape(eval_comp.cv_strategy)})</h2>
        <table><thead><tr><th>Metric</th><th>Baseline</th><th>Selected</th><th>Delta</th></tr></thead>
        <tbody>{m_rows}</tbody></table>
        <p>CV Baseline Mean: {eval_comp.cv_baseline_mean} | CV Selected Mean: {eval_comp.cv_selected_mean}</p>
        """

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Feature Selection Expert System Report</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; margin: 36px; color: #1a202c; line-height: 1.5; }}
  h1 {{ color: #1a365d; border-bottom: 2px solid #2b6cb0; padding-bottom: 8px; }}
  h2 {{ color: #2b6cb0; margin-top: 28px; }}
  table {{ border-collapse: collapse; width: 100%; margin: 12px 0; font-size: 14px; }}
  th, td {{ border: 1px solid #cbd5e0; padding: 8px 10px; text-align: left; }}
  th {{ background-color: #edf2f7; }}
  .note {{ background: #ebf8ff; border-left: 4px solid #3182ce; padding: 10px 14px; margin: 14px 0; }}
</style>
</head>
<body>
  <h1>Feature Selection Expert System — Analysis Report</h1>
  <div class="note">{html.escape(rec_bundle.score_disclaimer)}</div>
  <h2>Dataset Profile</h2>
  <ul>
    <li><strong>Dimensions:</strong> {profile.n_rows:,} rows &times; {profile.n_cols} columns ({profile.n_features} eligible features)</li>
    <li><strong>Problem Type:</strong> {html.escape(profile.problem_type)}</li>
    <li><strong>Target Column:</strong> {html.escape(str(profile.target_column or 'None (Unsupervised)'))}</li>
    <li><strong>Missing Values:</strong> {profile.missing_pct:.2f}% | <strong>Duplicate Rows:</strong> {profile.n_duplicate_rows}</li>
    <li><strong>Fired Rules:</strong> {len(inf_result.forward_result.fired_rules)}</li>
  </ul>
  <h2>Top Recommended Feature-Selection Methods</h2>
  <table>
    <thead><tr><th>#</th><th>Method</th><th>Category</th><th>Suitability Score</th><th>Supporting Rules</th></tr></thead>
    <tbody>{top_rows}</tbody>
  </table>
  {sel_html}
  {eval_html}
</body>
</html>"""


def build_pdf_report_bytes(
    profile: DatasetProfile,
    inf_result: InferenceResult,
    rec_bundle: RecommendationBundle,
    sel_result: Optional[FeatureSelectionRunResult] = None,
    eval_comp: Optional[EvaluationComparison] = None,
) -> Optional[bytes]:
    """Generate a clean PDF report using ReportLab if installed."""
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas
    except ImportError:
        return None

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    w, h = letter
    y = h - 50

    def line(text: str, font: str = "Helvetica", size: int = 10, gap: int = 15) -> None:
        nonlocal y
        if y < 60:
            c.showPage()
            y = h - 50
        c.setFont(font, size)
        c.drawString(48, y, text[:105])
        y -= gap

    line("Feature Selection Expert System — Analysis Report", "Helvetica-Bold", 15, 24)
    line(f"Dataset: {profile.n_rows:,} rows x {profile.n_features} eligible features | Problem: {profile.problem_type}", "Helvetica", 10, 16)
    line(f"Target: {profile.target_column or 'Unsupervised'} | Missing: {profile.missing_pct:.2f}% | Fired Rules: {len(inf_result.forward_result.fired_rules)}", "Helvetica", 10, 20)

    line("Top Recommended Methods (Heuristic Suitability Score 0-100):", "Helvetica-Bold", 12, 18)
    for idx, r in enumerate(rec_bundle.ranked_methods[:8], start=1):
        line(f"  {idx}. {r.display_name} ({r.category}) — Score: {r.suitability_score:.1f}/100 | Rules: {', '.join(r.fired_supporting_rules) or 'Scoring model'}")

    if sel_result is not None:
        y -= 8
        line(f"Selection Run: {sel_result.method_name} ({sel_result.n_selected_features}/{sel_result.n_original_features} features, {sel_result.reduction_pct:.1f}% reduction)", "Helvetica-Bold", 11, 18)
        line("  Selected: " + ", ".join(sel_result.selected_features[:12]))

    if eval_comp is not None:
        y -= 8
        line(f"Leakage-Free Model Evaluation ({eval_comp.cv_strategy}):", "Helvetica-Bold", 11, 18)
        for k, v in eval_comp.baseline_metrics.items():
            line(f"  {k.upper()}: Baseline={v} | Selected={eval_comp.selected_metrics.get(k)} | Delta={eval_comp.metric_deltas.get(k, 0.0):+.5f}")

    c.save()
    return buf.getvalue()


def render_report_generator(
    df: pd.DataFrame,
    profile: DatasetProfile,
    inf_result: InferenceResult,
    rec_bundle: RecommendationBundle,
    sel_result: Optional[FeatureSelectionRunResult],
    eval_comp: Optional[EvaluationComparison],
) -> None:
    """Render export controls for CSV rankings, selected dataset, JSON details, HTML, and PDF."""
    import streamlit as st
    st.header("Report Generator & Export")

    json_str = build_recommendation_json(profile, inf_result, rec_bundle, sel_result, eval_comp)
    html_str = build_html_report(profile, inf_result, rec_bundle, sel_result, eval_comp)
    pdf_bytes = build_pdf_report_bytes(profile, inf_result, rec_bundle, sel_result, eval_comp)

    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "Download Recommendation Details (JSON)",
            data=json_str.encode("utf-8"),
            file_name="feature_selection_recommendations.json",
            mime="application/json",
            use_container_width=True,
        )
        st.download_button(
            "Download Analysis Report (HTML)",
            data=html_str.encode("utf-8"),
            file_name="feature_selection_report.html",
            mime="text/html",
            use_container_width=True,
        )
        if pdf_bytes is not None:
            st.download_button(
                "Download Analysis Report (PDF)",
                data=pdf_bytes,
                file_name="feature_selection_report.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

    with c2:
        if sel_result is not None:
            ranking_csv = sel_result.ranking_table.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Feature Rankings (CSV)",
                data=ranking_csv,
                file_name="feature_rankings.csv",
                mime="text/csv",
                use_container_width=True,
            )
            keep_cols = list(sel_result.selected_features)
            if isinstance(profile.target_column, str) and profile.target_column in df.columns:
                keep_cols.append(profile.target_column)
            sel_csv = df[keep_cols].to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Selected Dataset (CSV)",
                data=sel_csv,
                file_name="selected_dataset.csv",
                mime="text/csv",
                use_container_width=True,
            )
        else:
            st.info("Run a feature-selection method first to unlock CSV Feature Rankings and Selected Dataset exports.")

    with st.expander("Preview JSON Export"):
        st.code(json_str, language="json")
