"""Deterministic minimum-evidence pre-check for Agent 2 and Agent 3 (docs/MINIMUM_EVIDENCE.md, PY-155).

Before a node's model call, the required items for that action are looked up in the node input. An
item is known when its field is present and not null; a documented absence (an empty list, False)
counts as known. When a required item is unknown:
  - Agent 2 answers `indeterminate` for that item without a model call, naming the missing item;
  - Agent 3 abstains ("needs clinician judgement", abstain_reason minimum_evidence_missing).
Agent 4 already enforces its MUST_EXIST set (agents/agent4_insufficiency.py).

Fluid given and vasopressor status (TX2, TX3) are always known at a checkpoint: the checkpoint state is
assembled from the complete event lists, and a missing `resuscitation` or `vasopressor` key means none
was recorded by the cutoff (a documented absence), so they are not checked separately.

Not yet checked because the agent does not receive the item: the A1 R3 named alternative for W4,
and fluid-intolerance risk (comorbidities) for TX2. Passing them is a separate input change.
"""
from __future__ import annotations

_ABSENT = object()


def _get(obj, path):
    for part in path.split("."):
        if not isinstance(obj, dict) or part not in obj:
            return _ABSENT
        obj = obj[part]
    return obj


def _known(obj, path):
    value = _get(obj, path)
    return value is not _ABSENT and value is not None


A2_COMMON = [("agent1_context.tier", "Agent 1 tier"), ("agent1_context.shock_concern", "Agent 1 shock concern")]
A2 = {"W1": A2_COMMON, "W2": A2_COMMON, "W3": A2_COMMON + [("input.chief_complaint", "chief complaint")], "W4": A2_COMMON,
      "W5": A2_COMMON, "W3a": A2_COMMON, "W3b": A2_COMMON}  # PY-199

A3_TIER = [("input.agent1_result.tier", "Agent 1 tier"), ("input.agent1_result.shock_concern", "Agent 1 shock concern")]
A3 = {
    "TX1": A3_TIER + [("input.observed_antimicrobials", "antimicrobial administration status")],
    "TX2": A3_TIER + [(("input.checkpoint_state.vitals.map", "input.checkpoint_state.vitals.sbp"), "MAP or SBP"),
                      ("input.checkpoint_state.labs.lactate_initial", "initial lactate value or status")],
    "TX3": [(("input.checkpoint_state.vitals.map", "input.checkpoint_state.vitals.sbp"), "MAP or SBP")],
    "TX4": [("input.age", "age")],
    # PY-199: conditional nodes; their ask_when condition is checked before this table
    **{n: A3_TIER for n in ("TX5", "TX6", "TX7", "TX8", "TX9", "TX10")},
}


def missing(agent: str, node_id: str, case: dict) -> list[str]:
    """Required items that are unknown for this node, as 'label (field path)' strings.

    Agent 3 is checked against the pipeline's checkpoint contract (input.checkpoint_state); legacy
    standalone Agent 3 inputs (T1_state) are not checked."""
    if agent == "A3" and not isinstance((case.get("input") or {}).get("checkpoint_state"), dict):
        return []
    table = {"A2": A2, "A3": A3}[agent]
    out = []
    for paths, label in table.get(node_id, []):
        options = paths if isinstance(paths, tuple) else (paths,)
        if not any(_known(case, p) for p in options):
            out.append(f"{label} ({' or '.join(options)})")
    return out


def indeterminate_reply(items: list[str]) -> dict:
    """Agent 2 reply used instead of a model call when required items are unknown."""
    return {"answer": "indeterminate", "supporting_evidence": [], "opposing_evidence": [],
            "missing_information": [f"minimum evidence missing: {x}" for x in items],
            "confidence_pct": None, "deterministic": "minimum_evidence_precheck"}
