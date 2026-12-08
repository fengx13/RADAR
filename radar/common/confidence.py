"""Numeric self-reported confidence for every model-answered node (PY-151).

The model returns `confidence_pct`, an integer 0-100: its probability that an expert clinician
reviewing the same information would judge this node's answer correct. The verbal label is
derived from the number when shown (<50 low, 50-79 moderate, >=80 high), so the two can never
disagree. Self-reported confidence is not calibrated; evaluation measures its calibration.
"""
from __future__ import annotations

SCHEMA_LINE = ('"confidence_pct": <integer 0-100: your probability that an expert clinician reviewing '
               'the same information would judge this answer correct>')
LABEL_LINE = '"confidence": "low" | "moderate" | "high"'


def label(pct: int) -> str:
    return "low" if pct < 50 else ("moderate" if pct < 80 else "high")


def check_and_label(reply: dict) -> list[str]:
    """Validate confidence_pct without changing the reply. Returns failure codes.

    The verbal label is not stored in the reply; use label(reply["confidence_pct"]) where it is shown."""
    pct = reply.get("confidence_pct")
    if isinstance(pct, bool) or not isinstance(pct, (int, float)) or pct != int(pct) or not 0 <= pct <= 100:
        return [f"schema_invalid_confidence_pct:{pct!r}"]
    return []
