"""Repeat RADAR's final decisions k times on the same input and record their agreement.

Decision points: the final Agent 1 tier and the Agent 4 disposition (approved 2026-10-21), and
every node of Agent 2 (T0) and of Agent 3 at the last checkpoint where it ran (approved 2026-10-22,
PY-156). For A2/A3 the whole agent is rerun on its saved input and each node's answer is compared;
a node that a repeat did not reach counts as None (a disagreement). The primary run is answer 1; k-1 repeats use the same input at a sampling
temperature (default 1.0) so that agreement reflects the model's own stability. The
agreement is the confidence used by evaluation/confidence_threshold.py (ActionRef Module 3).
Repeats never change the pathway's recorded decisions.

PY-184 (Yana, 2026-10-26, cost): by default only the two decisions are repeated (final A1 tier and
A4 disposition). Set RADAR_CONSISTENCY_SCOPE=all to also repeat every A2/A3 node as in PY-156.
"""
from __future__ import annotations

import collections
import contextlib
import copy
from types import SimpleNamespace

from radar.agents import run_agent1, run_agent2, run_agent3, run_agent4, run_agent4_t0
from radar.common.provider_compat import cached_prompts
import os


def consistency_scope():
    scope = os.environ.get("RADAR_CONSISTENCY_SCOPE", "decisions")
    if scope not in ("decisions", "all"):
        raise ValueError("RADAR_CONSISTENCY_SCOPE must be 'decisions' or 'all'")
    return scope


# A1 tiers as an ordered scale (SSC 2026 Table 3). Shock does not change the tier's rank.
TIER_RANK = {"unlikely_sepsis": 0, "possible_sepsis": 1, "probable_sepsis": 2, "definite_sepsis": 3}


def tier_strength(answers):
    """Mean tier rank over the valid repeats, scaled to 0-1 (0 = all unlikely, 1 = all definite).

    Approved 2026-10-21 as A1's repeat-based score next to p_sepsis; evaluation only, never shown
    to clinicians or used to change the tier. None when no repeat gave a tier."""
    ranks = [TIER_RANK[a] for a in answers if a in TIER_RANK]
    return (round(sum(ranks) / (3 * len(ranks)), 3), len(ranks)) if ranks else (None, 0)


def _summary(answers, temperature, k, tiers=False):
    counts = collections.Counter(a for a in answers if a is not None)
    majority, top = (counts.most_common(1)[0] if counts else (None, 0))
    out = {"k": k, "answers": answers, "majority": majority,
           "agreement": round(top / len(answers), 3) if answers else None,
           "primary": answers[0] if answers else None, "repeat_temperature": temperature}
    if tiers:
        out["tier_strength"], out["tier_strength_n"] = tier_strength(answers)
    return out


def _node_answers(run):
    return {s.get("node"): s.get("answer") for s in (run or {}).get("trace") or [] if s.get("node")}


def _node_consistency(first_run, rerun, k, temperature):
    """Per-node agreement for an agent rerun k-1 times on the same input."""
    runs = [_node_answers(first_run)] + [_node_answers(rerun()) for _ in range(k - 1)]
    nodes = list(dict.fromkeys(n for r in runs for n in r))
    per_node = {n: _summary([r.get(n) for r in runs], temperature, k) for n in nodes}
    all_agree = sum(1 for n in nodes if per_node[n]["agreement"] == 1.0)
    return {"nodes": per_node, "nodes_fully_agreeing": all_agree, "n_nodes": len(nodes)}


def _repeat_args(args, temperature):
    values = dict(vars(args)); values["temperature"] = temperature; values["p_sepsis"] = False
    return SimpleNamespace(**values)


def add_consistency(envelope, case, client, config, args_for, k=5, temperature=1.0,
                    *, runner_factory=None, saved_stages=None):
    """args_for(config, decision_time=None) builds agent args exactly as the pipeline does.

    The repeats run with prompt caching on (PY-165): each repeat sends the primary call's prompt."""
    if k is None or k < 2:
        return envelope
    # The budgeted pilot runtimes (runner_factory) reserve and price text-only native requests, so
    # caching is applied only on the standard pipeline path.
    with (cached_prompts() if runner_factory is None else contextlib.nullcontext()):
        return _add_consistency(envelope, case, client, config, args_for, k, temperature,
                                runner_factory=runner_factory, saved_stages=saved_stages)


def _add_consistency(envelope, case, client, config, args_for, k, temperature, *, runner_factory, saved_stages):
    scope = consistency_scope()
    out = {"evaluation_status": "running", "planned_k": k, "scope": scope, "repeat_runs": []}
    envelope["consistency"] = out

    def actual_input(agent, fallback, first):
        if saved_stages is None:
            return fallback
        source = fallback.get('input', fallback)
        checkpoint = source.get('checkpoint', {}).get('checkpoint_id') or source.get('checkpoint_id') or 'T0'
        matches = [s for s in saved_stages if s["agent"] == agent and s["result"] == first
                   and s.get('checkpoint_id') == checkpoint]
        if not matches or "actual_input" not in matches[-1]:
            raise ValueError("consistency_requires_saved_actual_input")
        return copy.deepcopy(matches[-1]["actual_input"])

    def repeated(agent, payload, args, index):
        model = (getattr(config, "agent_models", None) or {}).get(agent)
        if model:   # PY-196: a repeat runs on the same model as its agent's main pass
            args = SimpleNamespace(**{**vars(args), "model": model})
        runner = (runner_factory(agent, index) if runner_factory else
                  {"A1": run_agent1, "A2": run_agent2, "A3": run_agent3,
                   "A4": run_agent4, "A4_T0": run_agent4_t0}[agent].run_case)
        record = {"agent": agent, "repeat_index": index, "status": "started"}
        out["repeat_runs"].append(record)
        try:
            result = runner(copy.deepcopy(payload), client, args)
        except Exception as exc:
            record.update(status="incomplete", error_type=type(exc).__name__)
            out["evaluation_status"] = "incomplete"
            raise
        record.update(status="completed", result=copy.deepcopy(result.get("result")),
                      terminal=result.get("terminal"))
        return result
    # final Agent 1 tier: last checkpoint reassessment that ran, else T0
    a1_run, a1_case, decision_time = envelope.get("agent1_t0"), None, "T0"
    for cp in envelope.get("checkpoints") or []:
        if cp.get("agent1_case") and cp.get("agent1_reassessment"):
            a1_run, a1_case, decision_time = cp["agent1_reassessment"], cp["agent1_case"], "checkpoint"
    if a1_case is None:
        a1_case = {"case_id": envelope.get("case_id"), "stay_id": case.get("stay_id"),
                   "input": envelope.get("t0_state") or {},
                   "mock_agent1_answers": ((case.get("engineering_mocks") or {}).get("agent1_t0") or {}) if config.dry_run else {}}
    if a1_run:
        a1_case = actual_input("A1", a1_case, a1_run)
        args = _repeat_args(args_for(config, decision_time), temperature)
        answers = [(a1_run.get("result") or {}).get("tier")]
        for index in range(2, k + 1):
            answers.append((repeated("A1", a1_case, args, index).get("result") or {}).get("tier"))
        out["A1_final"] = _summary(answers, temperature, k, tiers=True)
    # Agent 4 disposition at the checkpoint where it was given
    where = envelope.get("disposition_checkpoint")
    if where == "T0" and envelope.get("agent4_t0_input"):
        payload, role, first = envelope["agent4_t0_input"], "A4_T0", envelope.get("agent4_t0")
    else:
        cp = next((c for c in envelope.get("checkpoints") or [] if c.get("checkpoint_id") == where), None)
        if cp is None and saved_stages is not None:
            cp = next((c for c in reversed(envelope.get("checkpoints") or []) if c.get("agent4")), None)
        payload, role, first = (cp or {}).get("agent4_input"), "A4", (cp or {}).get("agent4")
    if payload and first:
        payload = actual_input(role, payload, first)
        args = _repeat_args(args_for(config), temperature)
        answers = [(first.get("result") or {}).get("disposition")]
        for index in range(2, k + 1):
            answers.append((repeated(role, payload, args, index).get("result") or {}).get("disposition"))
        out["A4_disposition"] = _summary(answers, temperature, k)
        out["A4_disposition"]["primary_status"] = (first.get("result") or {}).get("status")
    # Agent 2 (T0), every node (scope "all" only, PY-184)
    if scope == "all" and envelope.get("agent2_case") and envelope.get("agent2"):
        args = _repeat_args(args_for(config), temperature)
        payload = actual_input("A2", envelope["agent2_case"], envelope["agent2"])
        indices = iter(range(2, k + 1))
        out["A2_nodes"] = _node_consistency(
            envelope["agent2"], lambda: repeated("A2", payload, args, next(indices)), k, temperature)
    # Agent 3, every node, at the last checkpoint where it ran
    a3_cp = None if scope != "all" else next(
        (c for c in reversed(envelope.get("checkpoints") or []) if c.get("agent3_case") and c.get("agent3")), None)
    if a3_cp:
        args = _repeat_args(args_for(config), temperature)
        payload = actual_input("A3", a3_cp["agent3_case"], a3_cp["agent3"])
        indices = iter(range(2, k + 1))
        out["A3_nodes"] = _node_consistency(
            a3_cp["agent3"], lambda: repeated("A3", payload, args, next(indices)), k, temperature)
        out["A3_nodes"]["checkpoint"] = a3_cp.get("checkpoint_id")
    out["evaluation_status"] = "completed"
    return envelope
