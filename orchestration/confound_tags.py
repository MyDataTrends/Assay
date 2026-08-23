"""Confound tag system (P2-3, ADR-006/ADR-007).

A confound tag is a recorded limitation or alternative explanation attached
to an analysis artifact. Tags are not mere caveats: they are retrieval hooks.
When a later analysis in the same project touches the same domain, prior tags
are surfaced as context, which is how the knowledge web forms.

Tags live in the ``confound_tags`` table of ``local_data/cascade_learning.db``
(the same store the plan learner uses). "Domain" is pragmatically the dataset
name for now — a semantic domain classifier can refine this later without a
schema change.
"""
from __future__ import annotations

import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from utils.logging import get_logger

logger = get_logger(__name__)

_LEARNING_DB = Path(__file__).resolve().parents[1] / "local_data" / "cascade_learning.db"

SEVERITIES = ("low", "medium", "high")

# Manual chat phrasing: "note that this finding may be confounded by X",
# "this could be confounded by X", "note: confounded by X" ...
_MANUAL_PATTERN = re.compile(
    r"\b(?:may be|might be|could be|is|are)?\s*confounded by\s+(.+)$",
    re.IGNORECASE,
)


class ConfoundTagStore:
    """CRUD for confound tags in the cascade learning database."""

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path) if db_path else _LEARNING_DB
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS confound_tags (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    project_id TEXT NOT NULL,
                    artifact_id TEXT,
                    domain TEXT,
                    description TEXT NOT NULL,
                    severity TEXT DEFAULT 'medium',
                    created_at TEXT
                )
            """)
            conn.commit()

    def add_tag(
        self,
        project_id: str,
        description: str,
        domain: Optional[str] = None,
        artifact_id: Optional[str] = None,
        severity: str = "medium",
    ) -> int:
        """Store a confound tag; returns its row id."""
        if severity not in SEVERITIES:
            severity = "medium"
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.execute(
                """INSERT INTO confound_tags
                   (project_id, artifact_id, domain, description, severity, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (project_id, artifact_id, domain, description.strip(), severity,
                 datetime.now().isoformat()),
            )
            conn.commit()
            tag_id = cursor.lastrowid
        logger.info(f"Confound tag {tag_id} recorded for project {project_id}")
        return tag_id

    def get_tags(
        self,
        project_id: str,
        domain: Optional[str] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """Fetch tags for a project, optionally filtered by domain, newest first."""
        query = ("SELECT id, project_id, artifact_id, domain, description, "
                 "severity, created_at FROM confound_tags WHERE project_id = ?")
        params: list = [project_id]
        if domain:
            query += " AND (domain = ? OR domain IS NULL)"
            params.append(domain)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with sqlite3.connect(self.db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]


def parse_manual_confound(text: str) -> Optional[str]:
    """Extract a confound description from a chat message, or None.

    Matches phrasings like "note that this finding may be confounded by
    seasonal effects". Returns the full note (minus a leading "note that/:")
    so the recorded tag keeps the user's own framing.
    """
    if not _MANUAL_PATTERN.search(text):
        return None
    cleaned = re.sub(r"^\s*note(?:\s+that)?[:,]?\s*", "", text, flags=re.IGNORECASE)
    return cleaned.strip() or None


def auto_tags_from_result(result: Dict[str, Any], data=None) -> List[Dict[str, str]]:
    """Derive confound tags from an analysis result's quality signals.

    Specific over generic (ADR-005): each tag names the exact issue observed.
    Returns a list of {description, severity} dicts (not yet persisted).
    """
    tags: List[Dict[str, str]] = []

    # Missing data — name the worst offending columns
    if data is not None:
        try:
            missing = data.isna().mean()
            bad = missing[missing > 0.10].sort_values(ascending=False)
            if len(bad) > 0:
                cols = ", ".join(
                    f"{c} ({pct:.0%})" for c, pct in bad.head(3).items()
                )
                tags.append({
                    "description": (
                        f"Findings may be affected by missing data in: {cols}. "
                        f"Imputation or row exclusion could bias results."
                    ),
                    "severity": "high" if bad.iloc[0] > 0.3 else "medium",
                })
        except Exception:
            pass

    # Modeling quality signals from the pipeline itself
    if result.get("modeling_failed") and result.get("failure_reason"):
        tags.append({
            "description": f"Modeling was rejected: {result['failure_reason']}",
            "severity": "high",
        })
    if result.get("modeling_skipped") and result.get("failure_reason"):
        tags.append({
            "description": f"Modeling skipped: {result['failure_reason']}",
            "severity": "medium",
        })
    if result.get("needs_role_review"):
        tags.append({
            "description": (
                "Model quality fell below thresholds; inferred column roles "
                "may be wrong and should be reviewed before trusting results."
            ),
            "severity": "medium",
        })

    # Diagnostics from preprocessing (drift, misalignment, imputation scores)
    diagnostics = result.get("diagnostics") or {}
    drift = diagnostics.get("drift") or diagnostics.get("drift_report")
    if isinstance(drift, dict) and drift.get("drifted_columns"):
        cols = ", ".join(map(str, list(drift["drifted_columns"])[:3]))
        tags.append({
            "description": f"Distribution drift detected in: {cols}.",
            "severity": "medium",
        })

    return tags


_store: Optional[ConfoundTagStore] = None


def get_confound_store() -> ConfoundTagStore:
    """Get the global confound tag store."""
    global _store
    if _store is None:
        _store = ConfoundTagStore()
    return _store
