#!/usr/bin/env python3
"""RADAR vNext T0 plus result-triggered longitudinal replay orchestrator."""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import os
import pathlib
import sys
import time
from types import SimpleNamespace

from radar.agents import run_agent1
from radar.agents import run_agent2
from radar.agents import run_agent3
from radar.agents import run_agent4
from radar.agents import run_agent4_t0
from radar.agents.agent3_observed_treatment import build_observed_antimicrobials
from radar.pipeline.checkpoint_replay import build_checkpoint_plan
from radar.pipeline import risk_floor
from radar.pipeline import level_of_care   # PY-211
from radar.agents.agent4_safety import evaluate_icu_triggers
from radar.evaluation.evaluation_export import build_case_evaluation_export
from radar.common.integration_schema import FUTURE_OUTCOME_KEYS, integrated_case_skeleton, strip_inference_forbidden
from radar.pipeline.longitudinal_integration import (
    assemble_checkpoint_state,
    assemble_t0_agent4_state,
    agent1_leading_alternative,
    build_agent1_context,
    build_agent4_payload,
    build_agent4_t0_payload,
    build_treatment_state,
    build_workup_state,
    determine_t1_gate,
    reconcile_treatment,
)
from radar.common.run_provenance import model_runtime_metadata, new_run_metadata
from radar.pipeline.pipeline_batch import (
    add_batch_arguments,
    output_destination,
    run_batches,
    validate_longitudinal_cases,
    write_output,
)
from radar.common import paths
from radar.common.provider_compat import ModelRouter, cached_prompts, create_client, load_environment


HERE = pathlib.Path(__file__).resolve().parent
ROOT = paths.ROOT
def safe_print(value):
    text = str(value)
    encoding = sys.stdout.encoding or "utf-8"
    sys.stdout.write(text.encode(encoding, errors="backslashreplace").decode(encoding) + "\n")


def pipeline_config(
    dry_run: bool = True,
    model: str = "synthetic-stub",
    base_url: str | None = None,
    temperature: float = 0.0,
    seed: int = 7,
    replay_mode: str = "until_decision",
    continue_on_failure: bool = False,
    deployment_unavailable: list | None = None,
    p_sepsis: bool = False,
    consistency_k: int = 0,
    consistency_temperature: float = 1.0,
    downstream_context: str = "none",
    observation_watch: bool = False,
    prompt_cache_decisions: bool = False,
    agent_models: dict | None = None,
    risk_assist: bool = False,
    reassess_after_decision: bool = False,
    tx1_subgroups: bool = False,
    reassess_early: bool = False,
):
    return SimpleNamespace(
        dry_run=dry_run,
        model=model,
        base_url=base_url,
        temperature=temperature,
        seed=seed,
        replay_mode=replay_mode,
        continue_on_failure=continue_on_failure,
        deployment_unavailable=list(deployment_unavailable or []),
        p_sepsis=p_sepsis,
        consistency_k=consistency_k,
        consistency_temperature=consistency_temperature,
        downstream_context=downstream_context,
        observation_watch=observation_watch,
        prompt_cache_decisions=prompt_cache_decisions,
        agent_models=dict(agent_models or {}),
        risk_assist=risk_assist,
        reassess_after_decision=reassess_after_decision,
        tx1_subgroups=tx1_subgroups,
        reassess_early=reassess_early,
    )


def _reassessing(config, journey, waiting_replay) -> bool:
    """PY-218 (Yana, 2026-12-01): the disposition is advice; after it is given, Agent 1 and Agent 3 keep
    reassessing at every later checkpoint with new results, and Agent 4 only checks for ICU escalation in code."""
    return bool(getattr(config, "reassess_after_decision", False)) and journey is None and waiting_replay is None


ICU_MODEL_ESCALATE = 0.7   # PY-225: ICU model (riskmodel.fit_floor --target outcomes.<ICU>) escalation cutoff
ICU_MODEL_CONFIRM = 0.1    # PY-226: an ICU level from the triage model alone needs the ICU model at or above this


def _icu_confirm(envelope: dict, case: dict, a4_result: dict | None, cutoff, where: str) -> None:
    """PY-226 (Yana, 2026-12-03): an ICU level decided by the MultiTask triage model alone (no ICU rule fired) is
    kept only when the time-aware ICU model is at or above ICU_MODEL_CONFIRM; otherwise it becomes observation
    and a later checkpoint restores ICU from the same cutoff. ICU levels from the rules are never changed."""
    loc = (a4_result or {}).get("level_of_care") or {}
    if envelope.get("final_simulated_disposition") != "ICU" or loc.get("decided_by") != "triage_model":
        return
    scored = risk_floor.risk_at(case, cutoff, env="RADAR_ICU_MODEL") if isinstance(cutoff, (int, float)) else None
    if scored is None or scored[0] >= ICU_MODEL_CONFIRM:
        return
    envelope["final_simulated_disposition"] = "observation"
    envelope["icu_unconfirmed"] = {"at": where, "score": round(scored[0], 4), "cutoff": ICU_MODEL_CONFIRM}


def _icu_model_escalate(envelope: dict, case: dict, checkpoint: dict, cutoff) -> None:
    """PY-225 (Yana, 2026-12-03): after a non-ICU disposition, escalate to ICU when the structured ICU model
    (RADAR_ICU_MODEL; what is known at the time) is at or above ICU_MODEL_ESCALATE. Never lowers a level."""
    scored = risk_floor.risk_at(case, cutoff, env="RADAR_ICU_MODEL") if isinstance(cutoff, (int, float)) else None
    if scored is None:
        return
    cut = ICU_MODEL_CONFIRM if envelope.get("icu_unconfirmed") else ICU_MODEL_ESCALATE   # PY-226
    checkpoint["icu_model"] = {"score": round(scored[0], 4), "cutoff": cut, "model_time": scored[2],
                               "escalated": False}
    if scored[0] >= cut and envelope.get("final_simulated_disposition") not in (None, "ICU"):
        envelope["final_simulated_disposition"] = "ICU"
        envelope["disposition_checkpoint"] = checkpoint.get("checkpoint_id")
        checkpoint["icu_model"]["escalated"] = True
        if envelope.get("reassess_after_decision") is not None:
            envelope["reassess_after_decision"]["escalated_to_icu_at"] = checkpoint.get("checkpoint_id")


def _alternative_rank(a1_run) -> str | None:
    for step in (a1_run or {}).get("trace") or []:
        if isinstance(step, dict) and step.get("node") in ("R3a", "R3b"):
            return step.get("answer")
    return None


def _decision_cache(config):
    """PY-192: with k >= 2 repeats of the final A1 tier and A4 disposition (PY-184), the main-pass A1/A4
    prompts are written to the prompt cache so every repeat reads them. Command-line runs only
    (prompt_cache_decisions); the budgeted pilot runtimes reserve uncached request bodies."""
    if getattr(config, "prompt_cache_decisions", False) and (getattr(config, "consistency_k", 0) or 0) >= 2:
        return cached_prompts()
    return contextlib.nullcontext()


def _args(config, decision_time: str | None = None, agent: str | None = None):
    values = {
        "dry_run": config.dry_run,
        # PY-196: an agent may run on its own model (--agent-model A4=claude-sonnet-5-5)
        "model": (getattr(config, "agent_models", None) or {}).get(agent, config.model),
        "temperature": config.temperature,
        "seed": config.seed,
    }
    if decision_time is not None:
        values["decision_time"] = decision_time
        values["p_sepsis"] = getattr(config, "p_sepsis", False)
    return SimpleNamespace(**values)


def _evaluation_only(case: dict) -> dict | None:
    hidden: dict = {}
    for key in FUTURE_OUTCOME_KEYS:
        if key in case and key != "evaluation_only":
            hidden[key] = case[key]
    if isinstance(case.get("evaluation_only"), dict):
        hidden.update(case["evaluation_only"])
    return hidden or None


def _stop(envelope: dict, status: str, stage: str, reason: str) -> dict:
    envelope["status"] = status
    envelope["stopped_at"] = stage
    envelope["stop_reason"] = reason
    envelope["evaluation_export"] = build_case_evaluation_export(envelope)
    return envelope


def _deep_merge(base: dict, override: dict) -> dict:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def load_cases(path: pathlib.Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "cases" in data:
        defaults = data.get("defaults") or {}
        return [_deep_merge(defaults, case) for case in data["cases"]]
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return [data]
    raise ValueError("pipeline input must be a case object, list, or {'cases': [...]}")


def _mocks_for_checkpoint(mocks: dict, checkpoint_id: str) -> dict:
    checkpoint = ((mocks.get("checkpoints") or {}).get(checkpoint_id) or {})
    return {
        "agent1": checkpoint.get("agent1") or mocks.get("agent1_reassessment") or mocks.get("agent1_t1") or {},
        "agent3": checkpoint.get("agent3") or mocks.get("agent3") or {},
        "agent4": checkpoint.get("agent4") or mocks.get("agent4") or {},
    }


def _set_legacy_aliases(envelope: dict, checkpoint: dict, agent4_payload: dict):
    """Retain read compatibility while checkpoints[] is the canonical trace."""
    if envelope.get("agent1_t1") is not None:
        return
    envelope["t1_state"] = checkpoint["patient_state"]
    envelope["agent1_t1"] = checkpoint["agent1_reassessment"]
    envelope["agent3"] = checkpoint["agent3"]
    envelope["treatment_state"] = checkpoint["observed_treatment"]
    envelope["reconciliation"] = checkpoint["reconciliation"]
    envelope["agent4_input"] = strip_inference_forbidden(agent4_payload)
    envelope["agent4"] = checkpoint["agent4"]


def run_longitudinal_case(case: dict, client=None, config=None, *, agent_runners=None, research_waiting_end=None,
                          research_journey=None, research_sink=None, checkpoint_guard=None) -> dict:
    """Run T0 and only those reassessment checkpoints triggered by new results."""
    config = config or pipeline_config()
    waiting_replay = None
    if research_waiting_end is not None:
        from radar.evaluation.review.decision_support import SyntheticWaitingReplay
        waiting_replay = SyntheticWaitingReplay(case, research_waiting_end, client, config)
    journey = None
    if research_journey is not None:
        if research_waiting_end is not None:
            raise ValueError("research_waiting_modes_are_mutually_exclusive")
        from radar.pipeline.research_journey import ResearchJourney
        journey = ResearchJourney(case, research_journey, config)
        waiting_replay = journey
    runners = agent_runners or {}
    case_id = case.get("case_id")
    if not case_id:
        return {
            "case_id": None,
            "status": "invalid",
            "stopped_at": "input",
            "stop_reason": "missing case_id",
        }

    envelope = integrated_case_skeleton(case_id)
    if waiting_replay is not None:
        envelope["research_waiting_replay"] = waiting_replay.state
    envelope["stay_id"] = case.get("stay_id")
    envelope["status"] = "running"
    envelope["evaluation_only"] = _evaluation_only(case)
    envelope["t0_state"] = strip_inference_forbidden(case.get("t0_state") or {})
    mocks = (case.get("engineering_mocks") or {}) if config.dry_run else {}
    t0_time = case.get("t0_time", 0.0)

    a1_t0_case = {
        "case_id": case_id,
        "stay_id": case.get("stay_id"),
        "input": envelope["t0_state"],
        "mock_agent1_answers": mocks.get("agent1_t0") or {},
    }
    with _decision_cache(config):
        envelope["agent1_t0"] = runners.get("A1", run_agent1.run_case)(a1_t0_case, client, _args(config, "T0", "A1"))
    risk_floor.apply(envelope["agent1_t0"], case, 0.0, assist=getattr(config, "risk_assist", False))   # PY-191, PY-218: no-op unless RADAR_RISK_MODEL is set
    if envelope["agent1_t0"].get("result", {}).get("tier") == "abstained":
        return _stop(envelope, "upstream_abstain", "agent1_t0", "Agent 1 T0 abstained")

    pass_context = getattr(config, "downstream_context", "none") == "alt_comorb"   # PY-162 ablation arm
    a1_context = build_agent1_context(envelope["agent1_t0"], "T0", include_alternative=pass_context)
    a2_case = {
        "case_id": case_id,
        "input": envelope["t0_state"],
        "agent1_context": a1_context,
        "agent1_infection_evidence": next((s.get("answer") for s in envelope["agent1_t0"].get("trace") or []
                                           if isinstance(s, dict) and s.get("node") == "R1"), None),
    }
    envelope["agent2"] = runners.get("A2", run_agent2.run_case)(a2_case, client, _args(config, agent="A2"))
    envelope["agent2_case"] = a2_case          # kept so the k-repeat consistency check can rerun A2 exactly
    if envelope["agent2"].get("status") != "complete":
        return _stop(envelope, "upstream_abstain", "agent2", "Agent 2 did not complete")

    t0_agent4_state = assemble_t0_agent4_state(
        envelope["t0_state"], case.get("longitudinal_events") or {}, t0_time
    )
    t0_payload = build_agent4_t0_payload(
        case_id, t0_agent4_state, envelope["agent1_t0"], envelope["agent2"], t0_time
    )
    if config.dry_run:
        t0_payload["mock_llm_answers"] = mocks.get("agent4_t0") or {}
    envelope["agent4_t0_input"] = run_agent4_t0.sanitize_t0_payload(t0_payload)
    with _decision_cache(config):
        envelope["agent4_t0"] = runners.get("A4_T0", run_agent4_t0.run_case)(t0_payload, client, _args(config, agent="A4_T0"))
    level_of_care.apply_t0(envelope["agent4_t0"], t0_payload)   # PY-211: no-op unless RADAR_DISPO_MODEL is set
    t0_result = envelope["agent4_t0"].get("result") or {}
    # Ward at T0 is kept as the disposition but the replay continues through the checkpoints so the
    # patient can still be escalated to ICU (approved by Yana 2026-10-22, PY-157). Every other T0
    # decision ends the pathway as before.
    ward_watch = t0_result.get("status") == "decision" and t0_result.get("disposition") == "ward"
    if t0_result.get("status") == "decision":
        envelope["final_simulated_disposition"] = t0_result.get("disposition")
        envelope["disposition_checkpoint"] = "T0"
        if not ward_watch and not _reassessing(config, journey, waiting_replay):
            return _stop(envelope, "complete", "agent4_t0", "first valid T0 disposition finalized")
        if ward_watch:   # PY-226: only a T0 ward is a ward watch
            envelope["ward_watch"] = {"t0_disposition": "ward", "escalated_to_icu_at": None}
        if _reassessing(config, journey, waiting_replay):
            _icu_confirm(envelope, case, t0_result, 0.0, "T0")   # PY-226
    if t0_result.get("status") == "abstain":
        return _stop(envelope, "upstream_abstain", "agent4_t0", "T0 Agent 4 abstained")

    envelope["workup_state"] = build_workup_state(
        envelope["agent2"], case.get("observed_workup") or []
    )
    envelope["t1_gate"] = determine_t1_gate(envelope["workup_state"])
    checkpoint_plan = build_checkpoint_plan(
        envelope["workup_state"],
        case.get("checkpoint_boundaries"),
        case.get("longitudinal_events") or {},
    )
    if getattr(config, "reassess_early", False) and checkpoint_plan.get("status") == "ready":
        # PY-223 (Yana, 2026-12-03): reassess at 0.5 h and 1 h even without a new result (vital signs and
        # shock develop early; 8 of 80 septic shock visits had no checkpoint by 1 h)
        for cp in checkpoint_plan["checkpoints"]:
            if cp.get("checkpoint_status") == "skipped" and isinstance(cp.get("cutoff_time"), (int, float)) \
                    and cp["cutoff_time"] <= 1.0:
                cp.update(checkpoint_status="processed", skip_reason=None, time_triggered=True)
    envelope["checkpoint_plan"] = checkpoint_plan
    if checkpoint_plan["status"] == "not_ready":
        if ward_watch:
            return _stop(envelope, "complete", "agent4_t0", "T0 ward kept; no checkpoint to watch")
        if envelope["final_simulated_disposition"] is not None:   # PY-218: T0 decision kept as advice
            return _stop(envelope, "complete", "agent4_t0", "first valid T0 disposition; no checkpoint to reassess")
        return _stop(envelope, "t1_not_ready", "checkpoint_plan", checkpoint_plan["reason"])
    if checkpoint_plan["status"] != "ready":
        if ward_watch:
            return _stop(envelope, "complete", "agent4_t0", "T0 ward kept; no valid checkpoint plan to watch")
        if envelope["final_simulated_disposition"] is not None:   # PY-218
            return _stop(envelope, "complete", "agent4_t0", "first valid T0 disposition; no valid checkpoint plan")
        return _stop(envelope, "invalid", "t1_gate", checkpoint_plan["reason"])

    previous_agent1 = envelope["agent1_t0"]
    previous_decision_time = "T0"
    latest_replay_disposition = None
    primary_result = None
    reassessing = _reassessing(config, journey, waiting_replay)
    decided = reassessing and envelope["final_simulated_disposition"] is not None
    if reassessing:
        envelope["reassess_after_decision"] = {"decided_at": envelope.get("disposition_checkpoint"),
                                               "escalated_to_icu_at": None}

    for planned in checkpoint_plan["checkpoints"]:
        if research_sink is not None:
            # Preserve completed research context before the next stage can fail.
            research_sink({"partial_trajectory": copy.deepcopy(envelope)})
        if waiting_replay is not None and not waiting_replay.within_window(planned):
            break
        checkpoint = copy.deepcopy(planned)
        if (checkpoint["checkpoint_id"] == "Cfinal" and envelope["final_simulated_disposition"] is not None
                and not (journey is not None and journey.has_addendum(checkpoint_plan))):
            checkpoint["checkpoint_status"] = "skipped"
            checkpoint["skip_reason"] = "simulated_disposition_already_resolved"
        if checkpoint["checkpoint_status"] == "skipped":
            envelope["checkpoints"].append(checkpoint)
            continue

        checkpoint_id = checkpoint["checkpoint_id"]
        cutoff = checkpoint["cutoff_time"]
        if checkpoint_guard is not None:
            checkpoint_guard(checkpoint_id, cutoff)
        if checkpoint_id == "Cfinal" and journey is not None:
            envelope["latest_replay_disposition"] = latest_replay_disposition
            primary_result = _finish_longitudinal(copy.deepcopy(envelope), config, ward_watch, waiting_replay)
            if research_sink is not None:
                research_sink({"primary_trajectory": copy.deepcopy(primary_result)})
        state = assemble_checkpoint_state(
            case.get("longitudinal_events") or {},
            envelope["workup_state"],
            cutoff,
            checkpoint_id,
        )
        checkpoint["patient_state"] = state
        if (ward_watch and getattr(config, "observation_watch", False) and not reassessing
                and journey is None and waiting_replay is None):
            # PY-194 (Yana, 2026-10-26, cost): while a ward decision is watched, only the deterministic
            # ICU check (Agent 4 D1, Tier A triggers) runs; no model is called.
            safety = evaluate_icu_triggers(run_agent4.normalize_payload({
                "case_id": case_id, "checkpoint_id": checkpoint_id, "information_cutoff": cutoff,
                "patient_state": copy.deepcopy(strip_inference_forbidden(state))}))
            checkpoint["checkpoint_status"] = "processed_ward_watch_code_only"
            checkpoint["ward_watch_icu_check"] = {"icu": bool(safety["icu"]),
                                                  "triggers": [t.get("id") for t in safety["triggers"]]}
            envelope["checkpoints"].append(checkpoint)
            if safety["icu"]:
                envelope["final_simulated_disposition"] = "ICU"
                envelope["disposition_checkpoint"] = checkpoint_id
                envelope["ward_watch"]["escalated_to_icu_at"] = checkpoint_id
                checkpoint["stop_reason"] = "escalated from ward to ICU (deterministic ICU check)"
                break
            continue
        checkpoint_mocks = _mocks_for_checkpoint(mocks, checkpoint_id)

        a1_case = {
            "case_id": case_id,
            "input": {
                "checkpoint_state": state,
                "presentation_context": {
                    "as_of_time": t0_time,
                    "source": "historical_T0_presentation_not_current_reassessment",
                    **{key: copy.deepcopy(envelope["t0_state"][key])
                       for key in ("age", "sex", "chief_complaint", "triage_vitals", "comorbidities",
                                   "prior_history")  # triage_vitals: PY-177
                       if key in envelope["t0_state"]},
                },
                "checkpoint": {
                    "checkpoint_id": checkpoint_id,
                    "cutoff_time": cutoff,
                    "newly_available_results": checkpoint["newly_available_results"],
                },
                "agent1_prior_context": build_agent1_context(previous_agent1, previous_decision_time),
            },
            "mock_agent1_answers": checkpoint_mocks["agent1"],
        }
        with _decision_cache(config):
            checkpoint["agent1_reassessment"] = runners.get("A1", run_agent1.run_case)(
                a1_case, client, _args(config, "checkpoint", "A1")
            )
        risk_floor.apply(checkpoint["agent1_reassessment"], case, cutoff, assist=getattr(config, "risk_assist", False))   # PY-191, PY-218
        checkpoint["agent1_case"] = a1_case   # kept so pipeline.consistency can repeat the same input
        if checkpoint["agent1_reassessment"].get("result", {}).get("tier") == "abstained":
            checkpoint["stop_reason"] = "Agent 1 reassessment abstained"
            envelope["checkpoints"].append(checkpoint)
            if getattr(config, "continue_on_failure", False) or config.replay_mode == "until_decision":
                checkpoint["checkpoint_status"] = "processed_with_failure"
                continue
            return _stop(envelope, "upstream_abstain", checkpoint_id, checkpoint["stop_reason"])

        a3_case = {
            "case_id": case_id,
            "input": {
                "age": envelope["t0_state"].get("age"),
                "agent1_result": checkpoint["agent1_reassessment"].get("result"),
                "agent1_infection_evidence": next((s.get("answer") for s in checkpoint["agent1_reassessment"].get("trace") or []
                                                   if isinstance(s, dict) and s.get("node") == "R1"), None),
                **({"agent1_leading_alternative": (agent1_leading_alternative(checkpoint["agent1_reassessment"])
                                                   or agent1_leading_alternative(envelope["agent1_t0"])),
                    "comorbidities": copy.deepcopy(envelope["t0_state"].get("comorbidities"))}
                   if getattr(config, "downstream_context", "none") == "alt_comorb" else {}),
                "checkpoint_state": state,
                "observed_antimicrobials": build_observed_antimicrobials(
                    case.get("observed_treatment"), cutoff
                ),
                "checkpoint": {"checkpoint_id": checkpoint_id, "cutoff_time": cutoff},
            },
            "dry_run_answers": checkpoint_mocks["agent3"],
        }
        if getattr(config, "tx1_subgroups", False):   # PY-218: outside "input", so model prompts are unchanged
            a3_case["tx1_policy"] = "subgroups"
            a3_case["agent1_alternative_rank"] = _alternative_rank(checkpoint["agent1_reassessment"])
        checkpoint["agent3"] = runners.get("A3", run_agent3.run_case)(a3_case, client, _args(config, agent="A3"))
        checkpoint["agent3_case"] = a3_case    # kept so the k-repeat consistency check can rerun A3 exactly
        if checkpoint["agent3"].get("status") != "complete":
            checkpoint["stop_reason"] = "Agent 3 did not complete"
            envelope["checkpoints"].append(checkpoint)
            if getattr(config, "continue_on_failure", False) or config.replay_mode == "until_decision":
                checkpoint["checkpoint_status"] = "processed_with_failure"
                previous_agent1 = checkpoint["agent1_reassessment"]
                previous_decision_time = checkpoint_id
                continue
            return _stop(envelope, "upstream_abstain", checkpoint_id, checkpoint["stop_reason"])

        checkpoint["observed_treatment"] = build_treatment_state(
            case.get("observed_treatment") or {}, cutoff
        )
        if checkpoint["observed_treatment"].get("status") != "valid":
            checkpoint["stop_reason"] = "invalid observed treatment state"
            envelope["checkpoints"].append(checkpoint)
            if primary_result is not None:
                return journey.finish_addendum(primary_result, checkpoint)
            return _stop(envelope, "invalid", checkpoint_id, checkpoint["stop_reason"])
        checkpoint["reconciliation"] = reconcile_treatment(
            checkpoint["agent3"], checkpoint["observed_treatment"]
        )
        if decided:
            # PY-218: after the disposition, Agent 4 runs only its deterministic ICU check (no model call)
            safety = evaluate_icu_triggers(run_agent4.normalize_payload({
                "case_id": case_id, "checkpoint_id": checkpoint_id, "information_cutoff": cutoff,
                "patient_state": copy.deepcopy(strip_inference_forbidden(state))}))
            checkpoint["checkpoint_status"] = "processed_after_decision"
            checkpoint["after_decision_icu_check"] = {"icu": bool(safety["icu"]),
                                                      "triggers": [t.get("id") for t in safety["triggers"]]}
            checkpoint["stop_reason"] = None
            envelope["checkpoints"].append(checkpoint)
            if safety["icu"] and envelope["final_simulated_disposition"] != "ICU":
                envelope["final_simulated_disposition"] = "ICU"
                envelope["disposition_checkpoint"] = checkpoint_id
                envelope["reassess_after_decision"]["escalated_to_icu_at"] = checkpoint_id
                if envelope.get("ward_watch"):
                    envelope["ward_watch"]["escalated_to_icu_at"] = checkpoint_id
            _icu_model_escalate(envelope, case, checkpoint, cutoff)   # PY-225
            previous_agent1 = checkpoint["agent1_reassessment"]
            previous_decision_time = checkpoint_id
            continue

        agent4_payload = build_agent4_payload(
            case_id=case_id,
            t1_time=cutoff,
            t1_state=state,
            agent1_t1_run=checkpoint["agent1_reassessment"],
            agent2_run=envelope["agent2"],
            workup_state=envelope["workup_state"],
            agent3_run=checkpoint["agent3"],
            treatment_state=checkpoint["observed_treatment"],
            reconciliation=checkpoint["reconciliation"],
            checkpoint_id=checkpoint_id,
        )
        if getattr(config, "deployment_unavailable", None):
            agent4_payload["deployment_unavailable_fields"] = list(config.deployment_unavailable)
        if config.dry_run:
            agent4_payload["mock_llm_answers"] = checkpoint_mocks["agent4"]
        checkpoint["agent4_input"] = run_agent4.normalize_payload(agent4_payload)
        with _decision_cache(config):
            checkpoint["agent4"] = runners.get("A4", run_agent4.run_case)(agent4_payload, client, _args(config, agent="A4"))
        level_of_care.apply_checkpoint(checkpoint["agent4"], agent4_payload, envelope.get("agent4_t0"))   # PY-211
        result = checkpoint["agent4"].get("result") or {}
        checkpoint["stop_reason"] = None
        envelope["checkpoints"].append(checkpoint)
        _set_legacy_aliases(envelope, checkpoint, agent4_payload)
        if journey is not None:
            journey.annotate(checkpoint)
            if primary_result is not None:
                return journey.finish_addendum(primary_result, checkpoint)

        previous_agent1 = checkpoint["agent1_reassessment"]
        previous_decision_time = checkpoint_id
        if ward_watch:
            # only an ICU escalation changes the T0 ward disposition; other checkpoint answers are recorded
            if result.get("status") == "decision" and result.get("disposition") == "ICU":
                envelope["final_simulated_disposition"] = "ICU"
                envelope["disposition_checkpoint"] = checkpoint_id
                envelope["ward_watch"]["escalated_to_icu_at"] = checkpoint_id
                checkpoint["stop_reason"] = "escalated from T0 ward to ICU"
                if reassessing:
                    decided = True
                    continue
                break
            checkpoint["ward_watch_note"] = "T0 ward kept; this checkpoint's A4 answer does not change it"
            continue
        if waiting_replay is not None and waiting_replay.keep_waiting(checkpoint):
            continue
        if result.get("status") == "decision":
            latest_replay_disposition = result.get("disposition")
            watch = envelope.get("observation_watch")
            if (config.replay_mode == "until_decision" and result.get("disposition") == "observation"
                    and getattr(config, "observation_watch", False) and not reassessing
                    and journey is None and waiting_replay is None):
                # PY-188 (Yana, 2026-10-26): observation means continued monitoring, so the pathway keeps
                # reassessing at the next checkpoints (to C6) until ward, ICU or discharge is decided.
                if envelope["final_simulated_disposition"] is None:
                    envelope["final_simulated_disposition"] = "observation"
                    envelope["disposition_checkpoint"] = checkpoint_id
                    envelope["observation_watch"] = {"started_at": checkpoint_id, "changed_to": None,
                                                     "changed_at": None}
                checkpoint["observation_watch_note"] = "observation: reassess at the next checkpoint"
                continue
            if watch is not None and watch.get("changed_to") is None:
                watch.update(changed_to=result.get("disposition"), changed_at=checkpoint_id)
                envelope["final_simulated_disposition"] = result.get("disposition")
                envelope["disposition_checkpoint"] = checkpoint_id
            if envelope["final_simulated_disposition"] is None:
                envelope["final_simulated_disposition"] = result.get("disposition")
                envelope["disposition_checkpoint"] = checkpoint_id
            if (result.get("disposition") == "ward" and envelope["disposition_checkpoint"] == checkpoint_id
                    and config.replay_mode == "until_decision" and getattr(config, "observation_watch", False)
                    and not reassessing and journey is None and waiting_replay is None):
                # PY-193 (Yana, 2026-10-26): a ward decision at a checkpoint is watched like a T0 ward
                # (PY-157): later checkpoints can only escalate it to ICU.
                ward_watch = True
                envelope["ward_watch"] = {"t0_disposition": None, "ward_at": checkpoint_id,
                                          "escalated_to_icu_at": None}
                checkpoint["ward_watch_note"] = "ward: later checkpoints can only escalate to ICU"
                continue
            if reassessing:
                # PY-218: the disposition is advice; keep reassessing at the later checkpoints
                decided = True
                envelope["reassess_after_decision"]["decided_at"] = envelope["disposition_checkpoint"]
                _icu_confirm(envelope, case, result, cutoff, checkpoint_id)   # PY-226
                _icu_model_escalate(envelope, case, checkpoint, cutoff)   # PY-225
                continue
            if config.replay_mode in ("prospective", "until_decision"):
                checkpoint["stop_reason"] = "first valid final disposition"
                if journey is not None and checkpoint_id == "C6" and journey.has_addendum(checkpoint_plan):
                    continue
                break
        elif result.get("status") == "abstain" and config.replay_mode == "prospective":
            # until_decision: a clinician-assist request is recorded and the pathway goes on to the
            # next checkpoint with new results; it still stops at the first valid disposition.
            checkpoint["stop_reason"] = "Agent 4 abstained"
            break

    envelope["latest_replay_disposition"] = latest_replay_disposition
    if primary_result is not None:
        return journey.finish_addendum(primary_result, envelope["checkpoints"][-1])
    return _finish_longitudinal(envelope, config, ward_watch, waiting_replay)


def _finish_longitudinal(envelope, config, ward_watch, waiting_replay):
    if waiting_replay is not None and waiting_replay.unresolved_at_end(envelope):
        return _stop(envelope, "observation_window_ended", waiting_replay.state["last_assessed_checkpoint"],
                     "research window ended with unresolved waiting observation")
    if ward_watch:
        esc = envelope["ward_watch"]["escalated_to_icu_at"]
        at = envelope["ward_watch"].get("ward_at") or "T0"
        return _stop(envelope, "complete", esc or ("agent4_t0" if at == "T0" else at),
                     f"{at} ward escalated to ICU at {esc}" if esc else f"{at} ward kept after watching all checkpoints")
    if envelope["final_simulated_disposition"] is not None and envelope.get("reassess_after_decision"):
        esc = envelope["reassess_after_decision"].get("escalated_to_icu_at")
        return _stop(envelope, "complete", envelope["disposition_checkpoint"],
                     "disposition kept as advice; reassessed to the last checkpoint"
                     + (f"; escalated to ICU at {esc}" if esc else ""))
    if envelope["final_simulated_disposition"] is not None:
        return _stop(
            envelope,
            "complete",
            envelope["disposition_checkpoint"],
            "first valid final disposition ended prospective pathway"
            if config.replay_mode == "prospective"
            else "first valid final disposition ended the pathway after clinician-assist requests"
            if config.replay_mode == "until_decision"
            else "full replay completed; first disposition preserved",
        )
    last = next(
        (checkpoint for checkpoint in reversed(envelope["checkpoints"]) if checkpoint.get("checkpoint_status") == "processed"),
        None,
    )
    if last and _result_status(last.get("agent4")) == "abstain":
        return _stop(envelope, "upstream_abstain", last["checkpoint_id"], "Agent 4 abstained")
    return _stop(envelope, "checkpoint_not_ready", "checkpoints", "no final disposition was produced")


def _result_status(run: dict | None):
    return ((run or {}).get("result") or {}).get("status")


def create_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--infile",
        default=str(paths.DATA / "pipeline_synthetic_cases.json"),
        help="externally assembled longitudinal case JSON",
    )
    parser.add_argument("--out", default=str(paths.DATA / "pipeline_run.json"))
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--model", default=os.environ.get("RADAR_MODEL", "claude-sonnet-5-5"))
    parser.add_argument("--agent-model", action="append", default=[], metavar="AGENT=MODEL",
                        help="PY-196: run one agent on another model (A1, A2, A3, A4_T0, A4); repeatable")
    parser.add_argument("--provider", choices=("auto", "openai", "anthropic"),
                        default=os.environ.get("RADAR_PROVIDER", "anthropic"))
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible endpoint")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--pilot-mode", action="store_true")
    # One operating mode since 2026-10-21: continue after a clinician-assist request or an upstream
    # failure, stop at the first valid disposition. prospective/full remain only for internal pilots.
    parser.add_argument("--replay-mode", choices=("until_decision",), default="until_decision")
    parser.add_argument("--deployment-unavailable", action="append", default=[],
                        metavar="FIELD",
                        help="checkpoint Agent 4 field this data source never records, e.g. "
                             "patient_state.oxygen_requirement for MIMIC-IV-ED; it cannot block a "
                             "disposition and the uncertainty ceiling prevents discharge")
    parser.add_argument("--resume", action="store_true",
                        help="continue an interrupted run: keep the cases already in the output file "
                             "(except runner_error) and process only the rest; implies --force")
    parser.add_argument("--p-sepsis", action="store_true",
                        help="Agent 1 also records a numeric sepsis probability (calibration only)")
    parser.add_argument("--consistency-k", type=int, default=0,
                        help="repeat the final A1 tier and the A4 disposition k times (k>=2) for confidence")
    parser.add_argument("--consistency-temperature", type=float, default=1.0)
    parser.add_argument("--risk-assist", action="store_true",
                        help="PY-218: the risk model also raises to probable (score >= 0.7) and lowers possible to unlikely")
    parser.add_argument("--reassess-after-decision", action="store_true",
                        help="PY-218: after the disposition, Agent 1 and Agent 3 keep reassessing at later checkpoints")
    parser.add_argument("--reassess-early", action="store_true",
                        help="PY-223: reassess at 0.5 h and 1 h even when no new result is available")
    parser.add_argument("--tx1-subgroups", action="store_true",
                        help="PY-218: antimicrobial timing (TX1) decided in code by patient group")
    parser.add_argument("--downstream-context", choices=("none", "alt_comorb"), default="none",
                        help="ablation (PY-162): alt_comorb also passes Agent 1's named leading alternative to "
                             "Agent 2 and Agent 3, and the T0 comorbidities to Agent 3")
    return add_batch_arguments(parser)


def load_env():
    load_environment(paths.ROOT)



def with_consistency(envelope: dict, case: dict, client, config) -> dict:
    """Optional repeated final decisions (pipeline.consistency); never changes the recorded pathway."""
    k = getattr(config, "consistency_k", 0) or 0
    if k < 2 or envelope.get("status") not in ("complete", "upstream_abstain", "checkpoint_not_ready"):
        return envelope
    from radar.pipeline.consistency import add_consistency
    return add_consistency(envelope, case, client, config, _args, k, getattr(config, "consistency_temperature", 1.0))


def previous_usage_total(meta: dict) -> dict:
    """Usage of all sessions behind an earlier output file (usage_total if present, else its session usage)."""
    if meta.get("usage_total"):
        return meta["usage_total"]
    return {name: (rt or {}).get("usage") for name, rt in (meta.get("model_runtime") or {}).items()}


def add_usage(a: dict, b: dict) -> dict:
    """Add per-agent usage counters. An agent missing from one side counts as zero calls there;
    an agent whose usage is recorded as unknown (None) stays unknown rather than becoming zero."""
    out = {}
    for name in sorted(set(a) | set(b)):
        if name not in a or name not in b:
            out[name] = a.get(name) if name in a else b.get(name)
            continue
        x, y = a[name], b[name]
        if x is None or y is None:
            out[name] = None
            continue
        out[name] = {k: (x.get(k) or 0) + (y.get(k) or 0) for k in sorted(set(x) | set(y))}
    return out


def main(argv=None):
    parser = create_parser()
    args = parser.parse_args(argv)
    if args.max_batches is not None and args.batch_size is None:
        parser.error("--max-batches requires --batch-size")
    try:
        cases = load_cases(pathlib.Path(args.infile))
        validate_longitudinal_cases(cases)
        destination = output_destination(args.out, args.infile, args.run_tag, args.force or args.resume)
        input_sha256 = hashlib.sha256(pathlib.Path(args.infile).read_bytes()).hexdigest()
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    run_metadata = new_run_metadata("radar-vnext", ROOT)
    config = pipeline_config(
        dry_run=args.dry_run,
        model="synthetic-stub" if args.dry_run else args.model,
        base_url=args.base_url,
        temperature=args.temperature,
        seed=args.seed,
        replay_mode=args.replay_mode,
        deployment_unavailable=args.deployment_unavailable,
        p_sepsis=args.p_sepsis,
        consistency_k=args.consistency_k,
        consistency_temperature=args.consistency_temperature,
        downstream_context=args.downstream_context,
        observation_watch=True,   # PY-188: CLI runs reassess observation patients
        prompt_cache_decisions=True,   # PY-192
        agent_models=dict(item.split("=", 1) for item in args.agent_model),
        risk_assist=args.risk_assist,
        reassess_after_decision=args.reassess_after_decision,
        tx1_subgroups=args.tx1_subgroups,
        reassess_early=args.reassess_early,
    )
    client = None
    if not args.dry_run:
        load_env()
        client = create_client(args.model, provider=args.provider, base_url=args.base_url)
        others = sorted(set(config.agent_models.values()) - {args.model})
        if others:   # PY-196: one adapter per model behind a router
            client = ModelRouter({args.model: client, **{m: create_client(m, provider=args.provider,
                                 base_url=args.base_url) for m in others}}, args.model)

    started = time.time()
    output = {
        "meta": {
            **run_metadata,
            "pipeline": "sepsis_ed_radar_longitudinal",
            "version": "0.3",
            "dry_run": args.dry_run,
            "model": config.model,
            "model_requested": args.model,
            "model_runtime": {
                "A1": model_runtime_metadata(run_agent1),
                "A2": model_runtime_metadata(run_agent2),
                "A3": model_runtime_metadata(run_agent3),
                "A4_T0": model_runtime_metadata(run_agent4_t0),
                "A4_checkpoint": model_runtime_metadata(run_agent4),
            },
            "base_url": args.base_url,
            "provider_configuration": getattr(client, "radar_provider", None),
            "sampling": {
                "temperature_requested": args.temperature,
                "seed_requested": args.seed,
                "parameter_support": {
                    "A1": dict(run_agent1.CAPS),
                    "A2": dict(run_agent2.CAPS),
                    "A3": dict(run_agent3.CAPS),
                    "A4_T0": dict(run_agent4_t0.CAPS),
                    "A4_checkpoint": dict(run_agent4.CAPS),
                },
                "reasoning_effort_requested": os.environ.get("RADAR_REASONING_EFFORT"),
            },
            "pilot_mode": args.pilot_mode,
            "replay_mode": args.replay_mode,
            "deployment_unavailable_fields": args.deployment_unavailable,
            "pipeline_mode": "sequential",
            "p_sepsis": args.p_sepsis,
            "downstream_context": args.downstream_context,
            "py218": {"risk_assist": args.risk_assist, "reassess_after_decision": args.reassess_after_decision,
                      "tx1_subgroups": args.tx1_subgroups, "reassess_early": args.reassess_early},
            "consistency": {"k": args.consistency_k, "temperature": args.consistency_temperature}
            if args.consistency_k >= 2 else None,
            "agent1_graph_version": run_agent1.GRAPH["version"],
            "agent_graph_versions": {
                "A1": run_agent1.GRAPH["version"],
                "A2": run_agent2.GRAPH["version"],
                "A3": run_agent3.GRAPH["version"],
                "A4_T0": run_agent4_t0.GRAPH["version"],
                "A4_checkpoint": run_agent4.GRAPH["version"],
            },
            "checkpoint_policy": "C0_5/C1/C3/C6 plus Cfinal only for new checkpoint-eligible evidence after 6h while disposition is unresolved",
            "clinical_validation": False,
            "n_input": len(cases),
            "n": 0,
            "input_sha256": input_sha256,
            "workers": args.workers,
            "batch_size": args.batch_size,
            "max_batches": args.max_batches,
            "run_tag": args.run_tag,
            "batch_summaries": [],
            "cohort_execution_complete": False,
            "runner_error_count": 0,
            "seconds": 0,
        },
        "results": [],
    }

    prior = []
    prior_usage = {}
    if args.resume and destination.exists():
        previous = json.loads(destination.read_text(encoding="utf-8"))
        prior = [r for r in previous.get("results", []) if r.get("status") != "runner_error"]
        done = {r["case_id"] for r in prior}
        all_cases = cases
        cases = [c for c in cases if c["case_id"] not in done]
        output["meta"]["resumed_from"] = {"kept": len(prior), "remaining": len(cases),
                                          "previous_run_id": previous.get("meta", {}).get("run_id")}
        # model_runtime.usage covers only this session; carry the earlier sessions forward
        # so usage_total counts every visit in the file (a resumed run was under-reported).
        prior_usage = previous_usage_total(previous.get("meta", {}))
        safe_print(f"resume: {len(prior)} cases kept, {len(cases)} remaining")
        if not cases:
            safe_print("nothing left to run")
            return 0
    else:
        all_cases = cases

    def publish_batch(results, batch_index, batch_n):
        results = prior + results
        output["results"] = results
        meta = output["meta"]
        meta["n"] = len(results)
        meta["cohort_execution_complete"] = len(results) == len(all_cases)
        meta["runner_error_count"] = sum(r.get("status") == "runner_error" for r in results)
        meta["seconds"] = round(time.time() - started, 3)
        meta["batch_summaries"].append({"batch": batch_index, "n": batch_n})
        for name, module in (("A1", run_agent1), ("A2", run_agent2), ("A3", run_agent3),
                             ("A4_T0", run_agent4_t0), ("A4_checkpoint", run_agent4)):
            meta["model_runtime"][name] = model_runtime_metadata(module)
        meta["usage_total"] = add_usage(prior_usage, {name: (rt or {}).get("usage") for name, rt in meta["model_runtime"].items()})
        meta["usage_total_note"] = ("usage summed over every session that produced the results in this file; "
                                    "model_runtime.usage is the current session only")
        write_output(destination, output)

    def timed_case(case):
        """Wall-clock seconds per case (pathway plus optional repeats), for the time-cost metric."""
        started_case = time.time()
        envelope = run_longitudinal_case(case, client=client, config=config)
        pathway_seconds = round(time.time() - started_case, 3)
        envelope = with_consistency(envelope, case, client, config)
        envelope["timing"] = {"pathway_seconds": pathway_seconds,
                              "case_seconds": round(time.time() - started_case, 3),
                              "workers": args.workers}
        return envelope

    results = run_batches(
        cases, timed_case,
        workers=args.workers, batch_size=args.batch_size, max_batches=args.max_batches,
        on_batch=publish_batch,
    )
    counts: dict[str, int] = {}
    for result in results:
        counts[result["status"]] = counts.get(result["status"], 0) + 1
    safe_print(f"pipeline statuses: {counts}")
    if not output["meta"]["cohort_execution_complete"]:
        safe_print(f"partial pilot: {len(output['results'])}/{len(all_cases)} cases processed")
    safe_print(f"-> {destination}")
    return 1 if output["meta"]["runner_error_count"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
