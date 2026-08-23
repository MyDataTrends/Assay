"""Persona as first-class execution context (ADR-001).

A PersonaContext captures what the user is trying to do right now — their
research posture — plus domain and audience hints. It is injected into
routing decisions, LLM prompts, and artifact generation. A query without a
persona degrades gracefully; the experience improves as context accumulates.

Postures (see ARCHITECTURE.md):
    validator    "I have a thesis. Stress-test it."
    explorer     "I don't know what I don't know."
    monitor      "Tell me when things change."
    benchmarker  "How does my situation compare?"
    storyteller  "I need to explain this to someone."
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, Iterable, Optional

POSTURES = ("validator", "explorer", "monitor", "benchmarker", "storyteller")


@dataclass
class PersonaContext:
    """Structured user context injected into routing and generation."""

    posture: str = "explorer"          # one of POSTURES
    domain: Optional[str] = None       # e.g. "macroeconomics", "real estate"
    industry: Optional[str] = None     # user-stated industry
    audience: Optional[str] = None     # "self" | "collaborator" | "decision_maker"
    confidence: float = 0.0            # 0.0-1.0 confidence in the inference
    source: str = "default"            # "declared" | "inferred" | "default"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PersonaContext":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})


# Trigger phrases per posture, matched against recent chat turns. Ordered dict
# semantics matter only for tie-breaking (first match wins on equal scores).
_POSTURE_SIGNALS: Dict[str, list] = {
    "validator": [
        r"\b(stress.?test|validate|verify|confirm|prove|disprove|is it true|am i right)\b",
        r"\b(my (thesis|hypothesis|belief|hunch|claim))\b",
        r"\b(support(s|ed)? (my|the) (claim|thesis|argument))\b",
    ],
    "monitor": [
        r"\b(alert|notify|watch|track|monitor|when .* changes?|keep an eye)\b",
        r"\b(every (day|week|month)|recurring|schedule)\b",
    ],
    "benchmarker": [
        r"\b(compare(d)? (to|with|against)|versus|vs\.?|benchmark|peer|industry average)\b",
        r"\b(how do(es)? (my|our|this) .* compare)\b",
        r"\b(market.?wide|local pattern)\b",
    ],
    "storyteller": [
        r"\b(present|presentation|explain (this|it) to|board|stakeholders?|slide|narrative|story)\b",
        r"\b(audience|convince|persuade)\b",
    ],
    "explorer": [
        r"\b(explore|discover|what patterns|anything interesting|don'?t know|surprise me)\b",
        r"\b(what (can|should) i look at)\b",
    ],
}

_AUDIENCE_SIGNALS = {
    "decision_maker": r"\b(board|executive|leadership|investor|ceo|cfo|decision.?maker|client)\b",
    "collaborator": r"\b(team|colleague|collaborator|coworker|peer review)\b",
    "self": r"\b(for (myself|me)|my own|personally)\b",
}


def infer_persona(turns: Iterable[str]) -> PersonaContext:
    """Infer a PersonaContext from recent user chat turns.

    Deterministic keyword inference — no LLM. Returns the default explorer
    posture with confidence 0.0 when nothing matches, so downstream code can
    distinguish "inferred" from "default".
    """
    text = " ".join(t.lower() for t in turns if t)
    if not text.strip():
        return PersonaContext()

    scores = {p: 0 for p in POSTURES}
    for posture, patterns in _POSTURE_SIGNALS.items():
        for pattern in patterns:
            if re.search(pattern, text):
                scores[posture] += 1

    best = max(scores, key=lambda p: scores[p])
    if scores[best] == 0:
        return PersonaContext()

    audience = None
    for aud, pattern in _AUDIENCE_SIGNALS.items():
        if re.search(pattern, text):
            audience = aud
            break

    # Confidence grows with corroborating signals, capped well below declared
    confidence = min(0.8, 0.4 + 0.2 * (scores[best] - 1))
    return PersonaContext(
        posture=best,
        audience=audience,
        confidence=confidence,
        source="inferred",
    )


def persona_prompt_fragment(persona: Optional[PersonaContext]) -> str:
    """Render a persona as a system-prompt fragment. Empty string when absent."""
    if persona is None:
        return ""
    bits = [f"The user's research posture is '{persona.posture}'"]
    if persona.domain:
        bits.append(f"working in the domain of {persona.domain}")
    if persona.industry:
        bits.append(f"industry: {persona.industry}")
    if persona.audience:
        bits.append(f"the eventual audience is: {persona.audience.replace('_', ' ')}")
    descriptor = {
        "validator": "They are stress-testing a thesis — prioritize evidence quality and surface anything that contradicts the claim.",
        "explorer": "They are exploring unfamiliar data — prioritize surfacing patterns and anomalies with confidence levels.",
        "monitor": "They track changes over time — prioritize trends, deltas, and thresholds.",
        "benchmarker": "They are comparing their situation against peers or the market — prioritize comparative context.",
        "storyteller": "They need to communicate findings — prioritize clarity, key evidence, and honest caveats.",
    }.get(persona.posture, "")
    fragment = "USER CONTEXT: " + "; ".join(bits) + ". " + descriptor
    return fragment.strip()
