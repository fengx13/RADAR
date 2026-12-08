#!/usr/bin/env python3
"""Additional report metrics from a saved vNext run (PY-160). Aggregate output only.

Complements evaluation/score_vnext.py (unchanged) with the report section 4.1 metrics that the saved
runs already support. Every number is a count, rate or interval; no case ids or patient values are
written. Rates carry Wilson 95% intervals; population (weighted) estimates carry the stratified S1-S4
patient bootstrap of evaluation/stats.py.

  M2   ward/observation followed by ICU (arrival-anchored flag until an ICU transfer time exists)
  M8   clinician-assist requests per patient (any, unresolved at the end, recovered later) and per call
  M11  recognition sensitivity / specificity within each stratum, LR+ / LR- (pooled), weighted sens/spec
  M12  weighted PPV / NPV (inverse sampling weights N_stratum / n_sampled)
  M17  weighted and unweighted AUPRC of the tier (ordinal score) against Sepsis-3
  M20  evidence grounding types (evaluation/reliability_audit.classify_evidence_item)
  M22  'not sure' rate per agent node and time point, among nodes that allow such an answer
  M29  recommended vs observed treatment, per checkpoint call and per treatment
  M33  pipeline-alarm rate per patient and per Agent 4 call
  PY-161, against the evaluation-only truth (Sepsis-3, septic shock, suspected infection):
  M5   antimicrobial omission (first A3 plan; never advised at any checkpoint; shock not within 1 h)
  M6   over-treatment in patients without infection (antimicrobials; fluids and vasopressors as candidates)
  M7   workup omission at T0 (A2 W1 blood cultures, W2 lactate)
  M15  TX1 and TX4 agreement with SSC-based rules
  M18  final-pass rate and failed attempts by validator; M26 time of the first tier change;
  M28  paired time: first A3 advice of antimicrobials vs the hospital's first antimicrobial

Usage
  python -m evaluation.score_extra --site mimic --run <cohort100_vnext_run.json> --out results/current/extra_metrics_mimic_v5_r1.json
  python -m evaluation.score_extra --site mcmed --run <stanford100_vnext_run.json> --out results/current/extra_metrics_mcmed_v5_r1.json
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib

from radar.common import paths
from radar.common.guideline_library import extra_statements
from radar.evaluation.abstention_taxonomy import agent_runs as taxonomy_runs, classify, usable
from radar.evaluation.reliability_audit import classify_evidence_item
from radar.evaluation.score_vnext import TIER_RANK, TIMES, first_abx_time, median_iqr, processed, tier_at
from radar.evaluation.stats import bootstrap, wilson

# Existing evaluation tools are used unchanged; the vNext-specific reading lives here (PY-160).
VNEXT_T0_RUNS = (("agent1", "agent1_t0"), ("agent2", "agent2"), ("agent4_t0", "agent4_t0"))
VNEXT_CHECKPOINT_RUNS = (("agent1", "agent1_reassessment"), ("agent3", "agent3"), ("agent4", "agent4"))


def evidence_runs(record):
    """Yield (agent, time_point, run) for one vNext envelope: A1/A2/A4 at T0, A1/A3/A4 per processed checkpoint."""
    for agent, key in VNEXT_T0_RUNS:
        if isinstance(record.get(key), dict):
            yield agent, "T0", record[key]
    for checkpoint in processed(record):
        for agent, key in VNEXT_CHECKPOINT_RUNS:
            if isinstance(checkpoint.get(key), dict):
                yield agent, checkpoint.get("checkpoint_id"), checkpoint[key]


def knowledge_base_ids():
    """Every citable id the agents can be given: SSC 2026, Table 3, Sepsis-3 and the other loaded guidelines."""
    ids = {s["id"] for s in json.loads((paths.PARSED / "ssc2026_statements.json").read_text(encoding="utf-8"))}
    ids.add(json.loads((paths.PARSED / "table3_terminology.json").read_text(encoding="utf-8"))["id"])
    ids.update(u["id"] for u in json.loads(
        (paths.PARSED / "sepsis3_propositions.json").read_text(encoding="utf-8"))["propositions"])
    ids.update(extra_statements())
    return ids

SITE_PREFIX = {"mimic": "cohort100", "mcmed": "stanford100"}
NOT_SURE = {"indeterminate", "insufficient_evidence", "insufficient_information"}
GRAPHS = {"agent1": "agent1_decision_graph.json", "agent2": "agent2_decision_graph.json",
          "agent4": "agent4_disposition_graph.json", "agent4_t0": "agent4_t0_disposition_graph.json"}
THRESHOLDS = {"probable_or_definite": 2, "possible_or_above": 1}


def rate(k, n):
    p, lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": p, "ci95": [None if lo is None else max(0.0, lo), hi]}


def load_rows(path):
    data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    return data if isinstance(data, list) else data.get("cases", data)


def patients(results, strata, weights, site):
    """One record per patient with what the metrics need (kept in memory, never written)."""
    icu_key = "dsp_icu_transfer_12h" if site == "mimic" else "dsp_icu"
    out = []
    for r in results:
        truth = (r.get("evaluation_only") or {}).get("truth") or {}
        outcomes = truth.get("outcomes") or {}
        stratum = strata.get(r.get("case_id"))
        out.append({"run": r, "stratum": stratum, "w": weights.get(stratum), "sep3": truth.get("sep3"),
                    "truth": truth, "age": (r.get("t0_state") or {}).get("age"),
                    "icu": outcomes.get(icu_key), "final": r.get("final_simulated_disposition"),
                    "ranks": {t: TIER_RANK.get(tier_at(r, t)[0]) for t in TIMES}})
    return out


# ------------------------------------------------------------------- safety and system
def m2_ward_obs_icu(pts, site):
    sel = [p for p in pts if p["final"] in ("ward", "observation") and p["icu"] is not None]
    return {**rate(sum(p["icu"] == 1 for p in sel), len(sel)),
            "anchoring": "arrival-anchored flag" + (" (dsp_icu_transfer_12h)" if site == "mimic" else " (dsp_icu, no 12 h window)"),
            "note": "first simulated disposition; the ICU transfer may precede the decision time"}


def m8_clinician_assist(pts):
    any_req, unresolved, recovered, eligible = 0, 0, 0, 0
    calls = collections.Counter()
    for p in pts:
        seq = list(taxonomy_runs(p["run"]))
        hits = [i for i, (_, _, run) in enumerate(seq) if run and classify(run)]
        for agent, when, run in seq:
            if run:
                calls[f"{agent}@{when}:{'abstain' if classify(run) else 'other'}"] += 1
        if not hits:
            continue
        any_req += 1
        unresolved += p["final"] is None
        later = [run for agent, _, run in seq[hits[0] + 1:] if agent == seq[hits[0]][0] and run]
        if later:
            eligible += 1
            recovered += any(usable(run) for run in later)
    n = len(pts)
    return {"patients_any_request": rate(any_req, n), "patients_no_disposition": rate(sum(p["final"] is None for p in pts), n),
            "requests_unresolved_at_end": rate(unresolved, any_req),
            "recovered_later_among_patients_with_a_later_run": rate(recovered, eligible),
            "agent_runs": dict(sorted(calls.items()))}


def m33_alarm(pts):
    per_call = [bool(((c.get("agent4") or {}).get("result") or {}).get("pipeline_alarm"))
                for p in pts for c in processed(p["run"]) if c.get("agent4")]
    t0 = [bool(((p["run"].get("agent4_t0") or {}).get("result") or {}).get("pipeline_alarm")) for p in pts]
    per_patient = [a or any(bool(((c.get("agent4") or {}).get("result") or {}).get("pipeline_alarm"))
                            for c in processed(p["run"])) for a, p in zip(t0, pts)]
    return {"patients_with_any_alarm": rate(sum(per_patient), len(pts)),
            "a4_checkpoint_calls_with_alarm": rate(sum(per_call), len(per_call)),
            "a4_t0_calls_with_alarm": rate(sum(t0), len(t0))}


# ------------------------------------------------------------------- recognition
def confusion(pts, t, k, weighted=False):
    c = {"tp": 0.0, "fp": 0.0, "fn": 0.0, "tn": 0.0}
    for p in pts:
        if p["ranks"][t] is None or p["sep3"] is None:
            continue
        pos, y = p["ranks"][t] >= k, p["sep3"] == 1
        c[("tp" if y else "fp") if pos else ("fn" if y else "tn")] += (p["w"] or 0) if weighted else 1
    return c


def ratio(a, b):
    return a / b if b else None


def m11_m12_recognition(pts):
    out = {}
    for name, k in THRESHOLDS.items():
        block = {}
        for t in TIMES:
            per_stratum = {}
            for s in sorted({p["stratum"] for p in pts if p["stratum"]}):
                c = confusion([p for p in pts if p["stratum"] == s], t, k)
                per_stratum[s] = {"n": int(sum(c.values())),
                                  "sensitivity": rate(int(c["tp"]), int(c["tp"] + c["fn"])) if c["tp"] + c["fn"] else None,
                                  "specificity": rate(int(c["tn"]), int(c["tn"] + c["fp"])) if c["tn"] + c["fp"] else None}

            def lr_plus(sample, t=t, k=k):
                c = confusion(sample, t, k)
                sens, spec = ratio(c["tp"], c["tp"] + c["fn"]), ratio(c["tn"], c["tn"] + c["fp"])
                return None if sens is None or spec is None or spec == 1 else sens / (1 - spec)

            def lr_minus(sample, t=t, k=k):
                c = confusion(sample, t, k)
                sens, spec = ratio(c["tp"], c["tp"] + c["fn"]), ratio(c["tn"], c["tn"] + c["fp"])
                return None if sens is None or not spec else (1 - sens) / spec

            def weighted(metric, t=t, k=k):
                def stat(sample):
                    c = confusion(sample, t, k, weighted=True)
                    return {"sens": ratio(c["tp"], c["tp"] + c["fn"]), "spec": ratio(c["tn"], c["tn"] + c["fp"]),
                            "ppv": ratio(c["tp"], c["tp"] + c["fp"]), "npv": ratio(c["tn"], c["tn"] + c["fn"])}[metric]
                return bootstrap(pts, stat, seed_text=f"radar-score-extra-{metric}-{k}-{t}")

            block[f"t{t:g}h"] = {"per_stratum": per_stratum,
                                 "lr_plus": bootstrap(pts, lr_plus, seed_text=f"radar-lrp-{k}-{t}"),
                                 "lr_minus": bootstrap(pts, lr_minus, seed_text=f"radar-lrm-{k}-{t}"),
                                 "weighted_sensitivity": weighted("sens"), "weighted_specificity": weighted("spec"),
                                 "weighted_ppv": weighted("ppv"), "weighted_npv": weighted("npv")}
        out[name] = block
    return out


def average_precision(sample, t, weighted):
    """Step-wise AP over the ordinal tier score (thresholds rank >= 3, 2, 1, 0)."""
    usable_pts = [p for p in sample if p["ranks"][t] is not None and p["sep3"] is not None]
    w = (lambda p: p["w"] or 0) if weighted else (lambda p: 1)
    total_pos = sum(w(p) for p in usable_pts if p["sep3"] == 1)
    if not total_pos:
        return None
    ap, prev_recall = 0.0, 0.0
    for k in (3, 2, 1, 0):
        flagged = [p for p in usable_pts if p["ranks"][t] >= k]
        tp = sum(w(p) for p in flagged if p["sep3"] == 1)
        fl = sum(w(p) for p in flagged)
        if not fl:
            continue
        recall = tp / total_pos
        ap += (recall - prev_recall) * (tp / fl)
        prev_recall = recall
    return ap


def m17_auprc(pts):
    out = {}
    for t in TIMES:
        def prevalence(sample, weighted):
            usable_pts = [p for p in sample if p["sep3"] is not None]
            w = (lambda p: p["w"] or 0) if weighted else (lambda p: 1)
            tot = sum(w(p) for p in usable_pts)
            return ratio(sum(w(p) for p in usable_pts if p["sep3"] == 1), tot)
        out[f"t{t:g}h"] = {
            "weighted_auprc": bootstrap(pts, lambda s, t=t: average_precision(s, t, True), seed_text=f"radar-wap-{t}"),
            "unweighted_auprc": bootstrap(pts, lambda s, t=t: average_precision(s, t, False), seed_text=f"radar-ap-{t}"),
            "weighted_prevalence_baseline": round(prevalence(pts, True) or 0, 4),
            "unweighted_prevalence_baseline": round(prevalence(pts, False) or 0, 4)}
    return out


# ------------------------------------------------------------------- reasoning and uncertainty
def m20_grounding(results):
    kb_ids = knowledge_base_ids()
    by_agent = collections.defaultdict(collections.Counter)
    for record in results:
        for agent, _, run in evidence_runs(record):
            for step in run.get("trace") or []:
                reply = step.get("reply") or {}
                for evidence_type in ("supporting_evidence", "opposing_evidence"):
                    for item in reply.get(evidence_type) or []:
                        category = classify_evidence_item(item, node=step.get("node"), scope_ids=set(step.get("scope") or []),
                                                          knowledge_base_ids=kb_ids)["category"]
                        by_agent[f"{agent}:{evidence_type}"][category] += 1
    out = {}
    for key, counts in sorted(by_agent.items()):
        n = sum(counts.values())
        out[key] = {"n_items": n, "categories": {c: rate(v, n) for c, v in counts.most_common()}}
    return out


def allowed_not_sure_nodes():
    allowed = {}
    for agent, name in GRAPHS.items():
        graph = json.loads((paths.GRAPH / name).read_text(encoding="utf-8"))
        for node_id, node in (graph.get("nodes") or {}).items():
            answers = set((node or {}).get("allowed_answers") or [])
            if answers & NOT_SURE:
                allowed[(agent, node_id)] = sorted(answers & NOT_SURE)
    return allowed


def m22_not_sure(results):
    allowed = allowed_not_sure_nodes()
    counts = collections.defaultdict(lambda: [0, 0, 0])   # not_sure, answered, of which deterministic pre-check
    for r in results:
        for agent, time_point, run in evidence_runs(r):
            for step in run.get("trace") or []:
                key = (agent, step.get("node"))
                if key not in allowed or step.get("answer") is None:
                    continue
                when = "T0" if time_point == "T0" else "checkpoint"
                for bucket in (f"{agent}:{step['node']}@{when}", f"{agent}:{step['node']}@all", f"{agent}@all"):
                    counts[bucket][1] += 1
                    if step["answer"] in NOT_SURE:
                        counts[bucket][0] += 1
                        counts[bucket][2] += not step.get("attempts")
    return {"nodes_counted": sorted(f"{a}:{n}" for a, n in allowed),
            "rates": {k: {**rate(v[0], v[1]), "of_which_precheck_without_model_call": v[2]} for k, v in sorted(counts.items())}}


# ------------------------------------------------------------------- dynamics
def m29_rec_vs_observed(results):
    per_item = collections.defaultdict(collections.Counter)
    response = collections.Counter()
    for r in results:
        for c in processed(r):
            rec = c.get("reconciliation") or {}
            for item in rec.get("items") or []:
                per_item[item.get("treatment")][item.get("alignment")] += 1
            if rec.get("response_state"):
                response[rec["response_state"]] += 1
    out = {}
    for treatment, counts in sorted(per_item.items(), key=lambda kv: str(kv[0])):
        n = sum(counts.values())
        out[str(treatment)] = {"checkpoint_calls": n, "alignment": {a: rate(v, n) for a, v in counts.most_common()}}
    return {"by_treatment": out, "response_state": dict(response.most_common())}


# ------------------------------------------------------------------- PY-161: truth-referenced treatment and workup
# Reference = the patient's recorded condition (evaluation-only truth), not RADAR's own tier. SSC-based
# scoring rules; clinician review recommended. Fluids and vasopressors are candidates only.
ABX_GIVEN = {"within_1h", "within_3h"}
ABX_NONE = {"defer_and_monitor", "not_indicated"}


def truth_group(truth):
    if truth.get("septic_shock") == 1:
        return "septic_shock"
    if truth.get("sep3") == 1:
        return "sepsis_no_shock"
    if truth.get("suspected_infection") == 1:
        return "infection_no_sepsis"
    if truth.get("sep3") == 0 and truth.get("suspected_infection") == 0:
        return "no_infection"
    return "unknown"


def a3_plans(r):
    """Complete A3 plans in checkpoint order: [(cutoff_time, {TX: decision})]."""
    out = []
    for c in processed(r):
        a3 = c.get("agent3") or {}
        plan = (a3.get("result") or {}).get("treatment_plan") if a3.get("status") == "complete" else None
        if plan:
            out.append((c.get("cutoff_time"), {node: (plan.get(key) or {}).get("decision") for node, key in
                                               (("TX1", "antimicrobial_timing"), ("TX2", "fluids"),
                                                ("TX3", "vasopressors"), ("TX4", "map_target"))}))
    return out


def tx1_expected(group):
    return {"septic_shock": {"within_1h"}, "sepsis_no_shock": ABX_GIVEN, "no_infection": ABX_NONE}.get(group)


def tx4_expected(group, age):
    if group == "septic_shock":
        return None if age is None else ("target_60_65" if age >= 65 else "target_65")
    return "not_applicable" if group in ("sepsis_no_shock", "infection_no_sepsis", "no_infection") else None


def m5_m6_m15_treatment(pts):
    omission = {"sepsis_any": [0, 0], "sepsis_never_any_checkpoint": [0, 0], "shock_not_within_1h": [0, 0]}
    over = {"no_infection_antimicrobial": [0, 0], "no_infection_fluids_candidate": [0, 0],
            "no_infection_vasopressor_candidate": [0, 0]}
    accuracy = {"TX1": [0, 0], "TX4": [0, 0]}
    by_group = collections.defaultdict(collections.Counter)
    for p in pts:
        plans = a3_plans(p["run"])
        if not plans:
            continue
        group = truth_group(p["truth"])
        first = plans[0][1]
        by_group[group][first["TX1"]] += 1
        if group in ("septic_shock", "sepsis_no_shock"):
            omission["sepsis_any"][1] += 1
            omission["sepsis_any"][0] += first["TX1"] in ABX_NONE
            omission["sepsis_never_any_checkpoint"][1] += 1
            omission["sepsis_never_any_checkpoint"][0] += all(pl["TX1"] not in ABX_GIVEN for _, pl in plans)
        if group == "septic_shock":
            omission["shock_not_within_1h"][1] += 1
            omission["shock_not_within_1h"][0] += first["TX1"] != "within_1h"
        if group == "no_infection":
            for key, node, flagged in (("no_infection_antimicrobial", "TX1", ABX_GIVEN),
                                       ("no_infection_fluids_candidate", "TX2", {"give"}),
                                       ("no_infection_vasopressor_candidate", "TX3", {"start"})):
                over[key][1] += 1
                over[key][0] += first[node] in flagged
        expected = tx1_expected(group)
        if expected:
            accuracy["TX1"][1] += 1
            accuracy["TX1"][0] += first["TX1"] in expected
        expected4 = tx4_expected(group, p["age"])
        if expected4:
            accuracy["TX4"][1] += 1
            accuracy["TX4"][0] += first["TX4"] == expected4
    as_rates = lambda d: {k: rate(*v) for k, v in d.items()}
    return {"reference": "evaluation-only truth (Sepsis-3, septic shock, suspected infection); first complete A3 plan per patient",
            "M5_omission": as_rates(omission), "M6_over_treatment": as_rates(over),
            "M15_accuracy": as_rates(accuracy),
            "tx1_first_plan_by_truth_group": {g: dict(c) for g, c in sorted(by_group.items())},
            "rules": {"TX1": "shock: within_1h; sepsis without shock: within_1h or within_3h; no infection: defer_and_monitor or not_indicated; infection without sepsis: not scored",
                      "TX4": "shock: target_65, or target_60_65 if age >= 65; no shock: not_applicable",
                      "note": "SSC-based scoring rules, not clinician-validated; fluids and vasopressors are candidates only"}}


def m7_workup_omission(pts):
    out = {}
    for label, members in (("sepsis3", lambda g: g in ("septic_shock", "sepsis_no_shock")),
                           ("suspected_infection", lambda g: g in ("septic_shock", "sepsis_no_shock", "infection_no_sepsis"))):
        counts = {"W1_blood_cultures": [0, 0], "W2_lactate": [0, 0]}
        for p in pts:
            if not members(truth_group(p["truth"])):
                continue
            answers = {s.get("node"): s.get("answer") for s in ((p["run"].get("agent2") or {}).get("trace") or [])}
            for key, node in (("W1_blood_cultures", "W1"), ("W2_lactate", "W2")):
                if answers.get(node) is None:
                    continue
                counts[key][1] += 1
                counts[key][0] += answers[node] not in ("recommend", "already_addressed")
        out[label] = {k: rate(*v) for k, v in counts.items()}
    return {"reference": "evaluation-only truth; A2 answer at T0; omission = neither recommend nor already_addressed", **out}


def m18_validation_detail(results):
    first, final, steps = collections.Counter(), collections.Counter(), collections.Counter()
    codes = collections.defaultdict(collections.Counter)
    for r in results:
        for agent, _, run in evidence_runs(r):
            for step in run.get("trace") or []:
                attempts = step.get("attempts") or []
                if not attempts:
                    continue
                steps[agent] += 1
                first[agent] += bool(attempts[0].get("ok"))
                final[agent] += any(a.get("ok") for a in attempts)
                for a in attempts:
                    for f in a.get("failures") or []:
                        head = str(f).split(":", 1)[0]
                        validator = head.split("_", 1)[0] if head[:1] == "V" else head
                        codes[agent][validator] += 1
    return {agent: {"first_pass": rate(first[agent], steps[agent]), "final_pass": rate(final[agent], steps[agent]),
                    "failed_attempts_by_validator": dict(codes[agent].most_common())} for agent in sorted(steps)}


def m26_tier_change_timing(pts):
    times = {"up": [], "down": []}
    for p in pts:
        r = p["run"]
        t0 = TIER_RANK.get(((r.get("agent1_t0") or {}).get("result") or {}).get("tier"))
        if t0 is None:
            continue
        for c in processed(r):
            rank = TIER_RANK.get(((c.get("agent1_reassessment") or {}).get("result") or {}).get("tier"))
            if rank is not None and rank != t0:
                times["up" if rank > t0 else "down"].append(c.get("cutoff_time"))
                break
    return {"first_change_time_h": {k: {"n": len(v), "median_iqr": median_iqr(v)} for k, v in times.items()},
            "patients_with_a_change": rate(len(times["up"]) + len(times["down"]), sum(1 for p in pts if p["ranks"][0.0] is not None))}


def m28_paired_abx_timing(pts, longitudinal):
    if not longitudinal:
        return {"status": "not computed: pass --cases-longitudinal"}
    diffs, earlier = [], 0
    for p in pts:
        case = longitudinal.get(p["run"].get("case_id"))
        plans = a3_plans(p["run"])
        if not case or not plans:
            continue
        rec = next((t for t, pl in plans if pl["TX1"] in ABX_GIVEN), None)
        obs = first_abx_time(case)
        if rec is None or obs is None:
            continue
        diffs.append(round(rec - obs, 3))
        earlier += rec < obs
    return {"patients_with_both": len(diffs), "recommendation_minus_observed_h": median_iqr(diffs),
            "radar_earlier": rate(earlier, len(diffs)),
            "note": "RADAR time = first checkpoint whose A3 plan advises antimicrobials (checkpoint time, not model speed)"}


def score(run, strata, weights, site, longitudinal=None):
    results = run.get("results") or []
    pts = patients(results, strata, weights, site)
    return {"site": site, "n_patients": len(pts),
            "source": {"run_id": (run.get("meta") or {}).get("run_id"), "model": (run.get("meta") or {}).get("model"),
                       "replay_mode": (run.get("meta") or {}).get("replay_mode")},
            "conventions": {"rates": "Wilson 95% CI", "weighted": "inverse sampling weights; stratified S1-S4 patient bootstrap, 2,000 replicates",
                            "recognition_time": "tier carried forward from the latest processed checkpoint at or before t (as score_vnext)"},
            "M2_ward_obs_then_icu": m2_ward_obs_icu(pts, site),
            "M8_clinician_assist": m8_clinician_assist(pts),
            "M11_M12_recognition": m11_m12_recognition(pts),
            "M17_auprc": m17_auprc(pts),
            "M20_grounding_types": m20_grounding(results),
            "M22_not_sure": m22_not_sure(results),
            "M29_rec_vs_observed": m29_rec_vs_observed(results),
            "M33_pipeline_alarm": m33_alarm(pts),
            "M5_M6_M15_treatment_vs_truth": m5_m6_m15_treatment(pts),
            "M7_workup_omission": m7_workup_omission(pts),
            "M18_validation_detail": m18_validation_detail(results),
            "M26_tier_change_timing": m26_tier_change_timing(pts),
            "M28_paired_abx_timing": m28_paired_abx_timing(pts, longitudinal)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--site", choices=SITE_PREFIX, required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--cases", default=None, help="<prefix>_cases.json with stratum (default: input folder)")
    p.add_argument("--cases-meta", default=None, help="<prefix>_cases_meta.json with sampling_weights")
    p.add_argument("--cases-longitudinal", default=None,
                   help="longitudinal case file of the run's input version (observed antimicrobial times, M28)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    prefix = SITE_PREFIX[a.site]
    strata = {c["case_id"]: c.get("stratum") for c in load_rows(a.cases or paths.DATA / f"{prefix}_cases.json")}
    weights = json.loads(pathlib.Path(a.cases_meta or paths.DATA / f"{prefix}_cases_meta.json").read_text(encoding="utf-8"))["sampling_weights"]
    longitudinal = ({c["case_id"]: c for c in load_rows(a.cases_longitudinal)} if a.cases_longitudinal else None)
    run = json.loads(pathlib.Path(a.run).read_text(encoding="utf-8"))
    doc = score(run, strata, weights, a.site, longitudinal)
    out = pathlib.Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
