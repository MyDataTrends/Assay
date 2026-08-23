"""Presentation Builder (P2-5, ADR-004) — the Persuade stage.

Distills an analysis result into a self-contained HTML brief calibrated for
an audience. The LLM (when available) phrases the thesis and evidence; the
deterministic fallback assembles the same sections from the result dict and
says so honestly. Confound tags become the caveats section — a presentation
without recorded caveats states that too (ADR-007: no confident output from
zero context).

The output is a single HTML string with inline CSS only — no external
scripts, stylesheets, or images — so the file renders anywhere and can be
shared as-is. Charts are rendered as pure HTML/CSS bars.
"""
from __future__ import annotations

import html
from datetime import datetime
from typing import Any, Dict, List, Optional

from utils.logging import get_logger

logger = get_logger(__name__)

AUDIENCES = ("self", "collaborator", "decision_maker")

_AUDIENCE_FRAMING = {
    "self": "Working notes — full detail, caveats inline.",
    "collaborator": "Shared with collaborators — methodology visible, caveats prominent.",
    "decision_maker": "Decision brief — findings first, methodology linked, caveats honest.",
}


def _extract_evidence(result: Dict[str, Any]) -> List[str]:
    """Deterministic evidence points from the result dict, strongest first."""
    evidence: List[str] = []

    metrics = result.get("metrics") or {}
    # Nested metrics (WorkflowManager) or flat (fallback paths)
    flat: Dict[str, Any] = {}
    for key, val in metrics.items():
        if isinstance(val, dict):
            flat.update({k: v for k, v in val.items() if isinstance(v, (int, float))})
        elif isinstance(val, (int, float)):
            flat[key] = val
    if "r2" in flat:
        evidence.append(f"Model fit: R² = {flat['r2']:.3f} on the assembled dataset.")
    if "accuracy" in flat:
        evidence.append(f"Classification accuracy: {flat['accuracy']:.1%}.")
    if "mae" in flat:
        evidence.append(f"Mean absolute error: {flat['mae']:.3f}.")

    fi = result.get("feature_importance")
    if isinstance(fi, dict) and fi:
        top = sorted(fi.items(), key=lambda kv: abs(kv[1]), reverse=True)[:3]
        names = ", ".join(name for name, _ in top)
        evidence.append(f"Strongest drivers in the model: {names}.")

    for insight in (result.get("insights") or [])[:3]:
        if isinstance(insight, str) and insight:
            evidence.append(insight)

    if result.get("rows"):
        evidence.append(
            f"Based on {result['rows']:,} records across "
            f"{result.get('columns', '?')} variables."
        )
    return evidence[:5]


def _llm_narrative(claim: str, audience: str, evidence: List[str], persona=None) -> Optional[Dict[str, str]]:
    """Ask the LLM for a thesis + framing. Returns None when unavailable."""
    try:
        from llm_manager.llm_interface import get_llm_completion, is_llm_available
        if not is_llm_available():
            return None
        evidence_str = "\n".join(f"- {e}" for e in evidence)
        prompt = f"""You are distilling a data analysis into a brief for a {audience.replace('_', ' ')} audience.

CORE CLAIM UNDER EXAMINATION: {claim}

EVIDENCE AVAILABLE:
{evidence_str}

Write:
THESIS: one sentence stating what the evidence supports (do not overclaim beyond the evidence)
FRAMING: two sentences connecting the evidence to the claim for this audience

Use exactly the labels THESIS: and FRAMING:."""
        response = get_llm_completion(prompt, max_tokens=250, temperature=0.3,
                                      persona=persona)
        if not response:
            return None
        thesis, framing = "", ""
        for line in response.splitlines():
            if line.strip().upper().startswith("THESIS:"):
                thesis = line.split(":", 1)[1].strip()
            elif line.strip().upper().startswith("FRAMING:"):
                framing = line.split(":", 1)[1].strip()
        if thesis:
            return {"thesis": thesis, "framing": framing}
    except Exception as e:
        logger.debug(f"LLM narrative skipped: {e}")
    return None


def _css_bar_chart(fi: Dict[str, float], top_n: int = 8) -> str:
    """Pure HTML/CSS horizontal bar chart — self-contained by construction."""
    items = sorted(fi.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top_n]
    if not items:
        return ""
    max_val = max(abs(v) for _, v in items) or 1.0
    rows = []
    for name, val in items:
        pct = abs(val) / max_val * 100
        rows.append(
            f'<div class="bar-row"><span class="bar-label">{html.escape(str(name))}</span>'
            f'<span class="bar-track"><span class="bar-fill" style="width:{pct:.1f}%"></span></span>'
            f'<span class="bar-value">{val:.3f}</span></div>'
        )
    return ('<div class="chart"><h3>Key drivers</h3>' + "".join(rows) + "</div>")


def build_presentation(
    result: Dict[str, Any],
    claim: str,
    audience: str = "collaborator",
    confound_tags: Optional[List[Dict[str, Any]]] = None,
    data_name: str = "",
    source_ref: str = "",
    persona=None,
) -> str:
    """Build a self-contained HTML presentation brief.

    Args:
        result: analysis result dict (run_workflow / stored artifact payload).
        claim: the user's core claim being presented.
        audience: "self" | "collaborator" | "decision_maker".
        confound_tags: prior confound tag dicts for the caveats section.
        data_name: dataset display name.
        source_ref: reference to the source notebook/artifact for the footer.
        persona: optional PersonaContext for LLM prompt enrichment.

    Returns:
        Complete HTML document as a string (inline CSS only).
    """
    if audience not in AUDIENCES:
        audience = "collaborator"
    confound_tags = confound_tags or []
    evidence = _extract_evidence(result)

    narrative = _llm_narrative(claim, audience, evidence, persona=persona)
    if narrative:
        thesis = narrative["thesis"]
        framing = narrative.get("framing", "")
        narrative_note = ""
    else:
        thesis = claim
        framing = ("The evidence below was extracted directly from the analysis "
                   "run; review it against the claim.")
        narrative_note = ("Narrative generated without an LLM — sections are "
                         "assembled verbatim from analysis output.")

    evidence_html = "".join(f"<li>{html.escape(e)}</li>" for e in evidence) or \
        "<li>No quantitative evidence was captured by this run.</li>"

    fi = result.get("feature_importance")
    chart_html = _css_bar_chart(fi) if isinstance(fi, dict) and fi else \
        '<p class="muted">No feature-importance chart available for this analysis.</p>'

    if confound_tags:
        caveats_html = "".join(
            f'<li><strong>[{html.escape(str(t.get("severity", "medium")))}]</strong> '
            f'{html.escape(str(t.get("description", t)))}</li>'
            for t in confound_tags[:5]
        )
    else:
        caveats_html = ("<li>No confounds were recorded for this analysis. "
                        "Absence of recorded caveats is not evidence the "
                        "finding is unconfounded.</li>")

    analysis_type = html.escape(str(result.get("analysis_type", "analysis")))
    generated = datetime.now().strftime("%Y-%m-%d %H:%M")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Assay Brief — {html.escape(claim[:60])}</title>
<style>
  body {{ font-family: Georgia, 'Times New Roman', serif; max-width: 760px;
         margin: 40px auto; padding: 0 24px; color: #1c2333; line-height: 1.6; }}
  header {{ border-bottom: 2px solid #C4773A; padding-bottom: 16px; margin-bottom: 28px; }}
  .kicker {{ font-family: ui-monospace, monospace; font-size: 11px; letter-spacing: 0.12em;
             text-transform: uppercase; color: #C4773A; }}
  h1 {{ font-size: 28px; font-weight: 500; margin: 8px 0 4px; }}
  h2 {{ font-size: 18px; margin-top: 32px; border-left: 3px solid #C4773A; padding-left: 10px; }}
  h3 {{ font-size: 14px; margin: 0 0 10px; }}
  .meta, .muted {{ color: #6b7687; font-size: 13px; }}
  .framing {{ font-style: italic; color: #4E5A6B; }}
  ul {{ padding-left: 22px; }}
  li {{ margin: 6px 0; }}
  .chart {{ background: #f6f7f9; border: 1px solid #e2e5ea; padding: 16px 18px;
            border-radius: 6px; margin-top: 12px; }}
  .bar-row {{ display: flex; align-items: center; gap: 10px; margin: 5px 0; font-size: 13px; }}
  .bar-label {{ width: 160px; text-align: right; overflow: hidden;
                text-overflow: ellipsis; white-space: nowrap; }}
  .bar-track {{ flex: 1; background: #e2e5ea; height: 14px; border-radius: 3px; }}
  .bar-fill {{ display: block; height: 100%; background: #C4773A; border-radius: 3px; }}
  .bar-value {{ width: 64px; font-family: ui-monospace, monospace; font-size: 12px; }}
  .caveats {{ background: #fdf6ec; border: 1px solid #ecd9b8; padding: 14px 18px 14px 14px;
              border-radius: 6px; }}
  footer {{ margin-top: 40px; padding-top: 14px; border-top: 1px solid #e2e5ea;
            font-size: 12px; color: #6b7687; }}
</style>
</head>
<body>
<header>
  <div class="kicker">Assay Brief · {analysis_type} · {html.escape(_AUDIENCE_FRAMING[audience])}</div>
  <h1>{html.escape(thesis)}</h1>
  <div class="meta">Dataset: {html.escape(data_name or "not recorded")} · Generated {generated}
  {('· ' + html.escape(narrative_note)) if narrative_note else ''}</div>
</header>

<p class="framing">{html.escape(framing)}</p>

<h2>Evidence</h2>
<ul>{evidence_html}</ul>

<h2>Key visual</h2>
{chart_html}

<h2>Caveats &amp; confounds</h2>
<div class="caveats"><ul>{caveats_html}</ul></div>

<footer>
  Source: {html.escape(source_ref) if source_ref else "Assay analysis run"} —
  this brief is a distillation; the methodology lives in the source notebook/artifact.
</footer>
</body>
</html>"""
