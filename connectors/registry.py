"""Connector registry: research postures meet public data (P2-4, ADR-001).

A thin persona-aware layer over the existing ``public_data`` connectors
(FRED, Census, World Bank — BLS is a future addition). It does three things:

1. ``suggest(persona, query)`` — ranked connector suggestions given the
   user's research posture and query wording.
2. ``search(query)`` — normalized dataset hits across connectors' known
   series catalogs (offline; FRED's live search is used when a key exists).
3. ``fetch(dataset_id)`` — "connector:series" → DataFrame ready for the
   CascadePlanner.

This module deliberately wraps rather than reimplements: the fetch logic,
caching, and rate limiting live in public_data.connectors.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd

from utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class Dataset:
    """A fetchable dataset surfaced by search()."""
    dataset_id: str          # "connector:series", e.g. "fred:UNRATE"
    connector_id: str
    series_id: str
    name: str
    description: str = ""
    frequency: str = ""
    category: str = ""


@dataclass
class ConnectorSuggestion:
    """A ranked suggestion produced by suggest()."""
    connector_id: str
    name: str
    reason: str
    score: float
    datasets: List[Dataset] = field(default_factory=list)


# Posture affinities from ARCHITECTURE.md's Research Postures table.
_POSTURE_CONNECTORS: Dict[str, List[str]] = {
    "validator": ["fred", "census"],
    "explorer": ["fred", "world_bank"],
    "monitor": ["fred"],            # + BLS when a connector exists
    "benchmarker": ["census"],      # + BLS/industry surveys when they exist
    "storyteller": [],              # uses whatever prior analysis used
}

# Query keywords → connector domains
_DOMAIN_SIGNALS: Dict[str, List[str]] = {
    "fred": [
        r"\b(gdp|unemploy|inflation|cpi|interest rate|fed(eral)? funds|treasury|"
        r"mortgage|payroll|labor force|recession|economic|economy|macro)\b",
    ],
    "census": [
        r"\b(population|census|demographic|median income|household|county|zip ?code|"
        r"state.level|poverty|education level)\b",
    ],
    "world_bank": [
        r"\b(world|global|countr(y|ies)|international|developing|gni|life expectancy|"
        r"emissions|worldwide)\b",
    ],
}


class ConnectorRegistry:
    """Persona-aware discovery over the public_data connectors."""

    def __init__(self, connectors: Optional[Dict[str, Any]] = None):
        """``connectors`` overrides the default set (used in tests)."""
        self._connectors = connectors or self._default_connectors()

    @staticmethod
    def _default_connectors() -> Dict[str, Any]:
        instances: Dict[str, Any] = {}
        try:
            from public_data.connectors.fred import FREDConnector
            instances["fred"] = FREDConnector()
        except Exception as e:
            logger.debug(f"FRED connector unavailable: {e}")
        try:
            from public_data.connectors.census import CensusConnector
            instances["census"] = CensusConnector()
        except Exception as e:
            logger.debug(f"Census connector unavailable: {e}")
        try:
            from public_data.connectors.world_bank import WorldBankConnector
            instances["world_bank"] = WorldBankConnector()
        except Exception as e:
            logger.debug(f"World Bank connector unavailable: {e}")
        return instances

    # ----- discovery -----
    def search(self, query: str, limit: int = 8) -> List[Dataset]:
        """Match the query against connectors' known series catalogs.

        Offline-first: matches names/descriptions/ids of each connector's
        ``get_available_series()``. No network calls.
        """
        tokens = [t for t in re.findall(r"[a-z]+", query.lower()) if len(t) > 2]
        if not tokens:
            return []

        hits: List[tuple] = []
        for cid, connector in self._connectors.items():
            try:
                series_list = connector.get_available_series()
            except Exception as e:
                logger.debug(f"Series listing failed for {cid}: {e}")
                continue
            for series in series_list:
                haystack = f"{series.id} {series.name} {series.description}".lower()
                score = sum(1 for t in tokens if t in haystack)
                # Partial-word credit: "unemployment" should hit "unemployment rate"
                score += sum(0.5 for t in tokens
                             if any(t[:5] in word for word in haystack.split()))
                if score > 0:
                    hits.append((score, Dataset(
                        dataset_id=f"{cid}:{series.id}",
                        connector_id=cid,
                        series_id=series.id,
                        name=series.name,
                        description=series.description,
                        frequency=series.frequency,
                        category=series.category,
                    )))

        hits.sort(key=lambda h: h[0], reverse=True)
        return [d for _, d in hits[:limit]]

    def suggest(self, persona, query: str = "", limit: int = 3) -> List[ConnectorSuggestion]:
        """Ranked connector suggestions for a posture + query.

        ``persona`` is a PersonaContext (or None). Scoring: posture affinity
        (from the Research Postures table) + keyword domain match from the
        query. Suggestions include matching datasets when the query names a
        recognizable series.
        """
        posture = getattr(persona, "posture", None) or "explorer"
        affinities = _POSTURE_CONNECTORS.get(posture, [])
        query_lower = (query or "").lower()

        scored: List[ConnectorSuggestion] = []
        for cid, connector in self._connectors.items():
            score = 0.0
            reasons = []
            if cid in affinities:
                score += 1.0
                reasons.append(f"fits the {posture} posture")
            for pattern in _DOMAIN_SIGNALS.get(cid, []):
                if query_lower and re.search(pattern, query_lower):
                    score += 1.5
                    reasons.append("matches the question's domain")
                    break
            if score <= 0:
                continue
            datasets = self.search(query, limit=3) if query else []
            datasets = [d for d in datasets if d.connector_id == cid]
            scored.append(ConnectorSuggestion(
                connector_id=cid,
                name=getattr(connector, "name", cid),
                reason="; ".join(reasons),
                score=score,
                datasets=datasets,
            ))

        scored.sort(key=lambda s: s.score, reverse=True)
        return scored[:limit]

    # ----- retrieval -----
    def fetch(self, dataset_id: str, **params) -> pd.DataFrame:
        """Fetch a dataset ("connector:series") as a DataFrame.

        The result is planner-ready: whatever frame the underlying connector
        returns can be placed in context["df"] for CascadePlanner.
        """
        if ":" not in dataset_id:
            raise ValueError(f"dataset_id must be 'connector:series', got {dataset_id!r}")
        cid, series_id = dataset_id.split(":", 1)
        connector = self._connectors.get(cid)
        if connector is None:
            raise KeyError(f"Unknown connector: {cid!r}")
        df = connector.fetch_data(series_id, **params)
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"Connector {cid} returned {type(df).__name__}, expected DataFrame")
        return df


_registry: Optional[ConnectorRegistry] = None


def get_connector_registry() -> ConnectorRegistry:
    """Get the global connector registry."""
    global _registry
    if _registry is None:
        _registry = ConnectorRegistry()
    return _registry
