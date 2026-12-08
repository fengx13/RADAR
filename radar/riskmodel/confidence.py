#!/usr/bin/env python3
"""Confidence score for each RADAR recommendation (ISSUES X-3 item 3; approved by Yana 2026-10-29, display pilot).

One gradient-boosted model per node family estimates the probability that a recommendation is correct
(PY-231: R1-R4 model the condition each Agent 1 node asks about; see a1_condition and displayed):
  A2  W1 blood cultures, W2 lactate, W5 panel, W3a urinalysis, W3b chest imaging: correct = what RADAR
      recommended matches what the clinicians did within 6 h (recommend/already_addressed vs ordered)
  A3  TX1 antimicrobial timing: correct = the answer fits the SSC-based rule for the recorded condition
      (score_extra.tx1_expected) and, when antimicrobials are advised, the clinicians gave them within 6 h of
      arrival (Yana 2026-10-29; --abx-window 0 uses the advised window after the checkpoint instead)
  A4  disposition (PY-228): correct = ICU / not ICU agrees with the record (MIMIC ICU within 12 h, MC-MED ED
      disposition ICU) when that outcome exists, with the ICU model score as a feature (RADAR_ICU_MODEL); otherwise as
      before: correct = no unsafe outcome after the decision (ward/observation/discharge: no ICU within
      12 h after the decision and no in-hospital death; ICU: ICU within 12 h after the decision, a critical
      event or death); visits without a usable transfer time are left out
Features: riskmodel.features.features_at (structured data visible at the checkpoint), the answer, checkpoint
time, A1 tier and shock, missing-information count, SOFA components resulted, k-repeat agreement (missing
when the run had no repeats). Reference labels are the clinicians' actions and outcomes, not ground truth.

  python -m riskmodel.confidence fit --pair RUN.json=CASES.json ... --out RADAR_output/riskmodel/confidence_pilot.pkl
  python -m riskmodel.confidence apply --model ... --pair RUN.json=CASES.json --case-id ID [--out scores.json]
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import pathlib
import pickle

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import StratifiedGroupKFold

from radar.evaluation.evaluate_agent4 import derive_decision_icu_transfer_12h
from radar.evaluation.score_extra import ABX_GIVEN, truth_group, tx1_expected
from radar.evaluation.score_new_nodes import load_coverage, observed
from radar.evaluation.score_vnext import TIER_RANK, first_abx_time, processed
from radar.riskmodel.features import features_at
from radar.pipeline import risk_floor

PARAMS = dict(max_iter=150, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=10, l2_regularization=1.0, random_state=7)
A2_NODES = {"W1": "blood_cultures", "W2": "lactate", "W5": "sepsis_lab_panel", "W3a": "urinalysis", "W3b": "chest_xray"}
A2_ANSWERS = {"recommend": 1.0, "already_addressed": 1.0, "not_indicated": 0.0, "indeterminate": 0.5}
TX1_ANSWERS = {"within_1h": 0, "within_3h": 1, "defer_and_monitor": 2, "not_indicated": 3}
DISPO = {"discharge": 0, "observation": 1, "ward": 2, "ICU": 3}
HORIZON = 6.0
# PY-231 (Yana, 2026-12-03): every item on the card has a number. Agent 1 nodes: a model of the condition the node
# asks about, labelled from the record; the card shows P(the stated answer is right) for a definite answer and the
# condition's likelihood for an undecided one. Items without a reference in the record take the number of the
# judgement that triggers them (CONDITION_OF).
A1_FAMILIES = {"R1": "R1", "R2": "R2", "R3a": "R3", "R3b": "R3", "R4": "R4"}
A1_ANSWERS = {"yes": 1.0, "no": 0.0, "indeterminate": 0.5,
              "alternative_more_likely": 1.0, "alternative_also_likely": 0.5, "alternative_less_likely": 0.25,
              "alternative_very_unlikely": 0.0}
A1_POSITIVE = {"yes", "alternative_more_likely"}
A1_NEGATIVE = {"no", "alternative_less_likely", "alternative_very_unlikely"}
CONDITION_OF = {  # item -> (condition family, answers that act on the condition)
    "W3": ("R1", {"recommend", "already_addressed"}), "W4": ("R3", {"recommend", "already_addressed"}),
    "W6": ("R3", {"recommend", "already_addressed"}), "W7": ("R3", {"recommend", "already_addressed"}),
    "W8": ("R3", {"recommend", "already_addressed"}),
    "TX2": ("R4", {"give"}), "TX3": ("R4", {"start"}), "TX4": ("R4", {"target_65", "target_60_65"}),
    "TX6": ("R4", {"balanced_crystalloid", "normal_saline", "saline"}), "TX7": ("R4", {"norepinephrine", "vasopressin", "epinephrine"}),
    "TX8": ("R4", {"give"}), "TX10": ("R4", {"recommend"}),
    "TX5": ("R1", {"anaerobes_only", "mrsa_only", "both", "pseudomonas_only", "mrsa", "pseudomonas"}), "TX9": ("R1", {"needed"}),
}


def a1_condition(case, family):
    """Record reference for the condition an Agent 1 node asks about (None when the record cannot tell)."""
    truth = (case.get("evaluation_only") or {}).get("truth") or {}
    if family == "R1":
        v = truth.get("suspected_infection")
        return None if v not in (0, 1) else float(v)
    if family == "R3":   # the alternative (non-infectious) explanation is the cause
        v = truth.get("suspected_infection")
        return None if v not in (0, 1) else float(v == 0)
    if family == "R2":
        b, s3 = truth.get("bedside_organ_dysfunction_at_triage"), truth.get("sep3")
        if b is None and s3 not in (0, 1):
            return None
        return float(bool(b) or s3 == 1)
    if family == "R4":   # shock or hypoperfusion in the record by 6 h: MAP < 65, lactate >= 2, or septic shock
        if truth.get("septic_shock") not in (0, 1):
            return None
        f = features_at(case, HORIZON)
        mmap, lac = f.get("min_map"), f.get("lab_serum_lactate")
        low = (mmap is not None and mmap == mmap and mmap < 65) or (lac is not None and lac == lac and lac >= 2)
        return float(bool(low) or truth.get("septic_shock") == 1)
    return None


def displayed(p_condition, answer, family=None):
    """(kind, percent) for the card: 'confidence' = P(answer right); 'likelihood' = P(condition) when undecided."""
    if answer in A1_POSITIVE:
        return "confidence", round(100 * p_condition, 1)
    if answer in A1_NEGATIVE:
        return "confidence", round(100 * (1 - p_condition), 1)
    return "likelihood", round(100 * p_condition, 1)
NAN = float("nan")


def load_pair(spec):
    run_path, case_path = spec.split("=", 1)
    run = json.loads(pathlib.Path(run_path).read_text(encoding="utf-8"))
    cases = json.loads(pathlib.Path(case_path).read_text(encoding="utf-8"))
    cases = {c["case_id"]: c for c in (cases if isinstance(cases, list) else cases["cases"])}
    return run, cases


def done_within(case, item, t=HORIZON):
    """Ordered by t: blood cultures by item name; lactate by any lactate item (serum_lactate, lactate_initial ...)."""
    match = (lambda name: "lactate" in str(name)) if item == "lactate" else (lambda name: name == item)
    return any(match(w.get("item")) and w.get("sample_time") is not None and w["sample_time"] <= t
               for w in case.get("observed_workup") or [])


def a1_context(run_or_cp, key):
    res = ((run_or_cp.get(key) or {}).get("result") or {})
    trace = (run_or_cp.get(key) or {}).get("trace") or []
    return {"tier_rank": float(TIER_RANK.get(res.get("tier"), NAN)) if res.get("tier") in TIER_RANK else NAN,
            "shock": 1.0 if res.get("shock_concern") else 0.0,
            "a1_missing": float(sum(len((s.get("reply") or {}).get("missing_information") or []) for s in trace))}


def sofa_resulted(cp):
    sofa = (((cp.get("agent1_case") or {}).get("input") or {}).get("checkpoint_state") or {}).get("sofa") or {}
    return float(len(sofa.get("components_available") or [])) if sofa else NAN


def agreement(run, point):
    rec = (run.get("consistency") or {}).get(point) or {}
    return float(rec["agreement"]) if rec.get("agreement") is not None else NAN


def node_agreement(run, agent_key, node):
    cons = run.get("consistency") or {}
    for key, val in cons.items():
        if key.startswith(agent_key) and isinstance(val, dict) and isinstance(val.get("nodes"), dict):
            a = (val["nodes"].get(node) or {}).get("agreement")
            if a is not None:
                return float(a)
    return NAN


def rows_for(run, case, coverage, abx_window):
    """Yield (family, features, label or None, description) for every recommendation in one run of one visit."""
    truth = (case.get("evaluation_only") or {}).get("truth") or {}
    out = []
    visit = f"{case.get('surrogate_id') or case.get('case_id')}"
    obs = observed(case, coverage)
    # A2 at T0
    a2 = run.get("agent2") or {}
    base = {**features_at(case, 0.0), **a1_context(run, "agent1_t0"), "t_cp": 0.0, "sofa_resulted": NAN}
    for step in a2.get("trace") or []:
        node = step.get("node")
        if node not in A2_NODES or step.get("answer") is None:
            continue
        item = A2_NODES[node]
        did = obs[item] if item in obs else done_within(case, item)
        rec = A2_ANSWERS.get(step["answer"])
        label = None if rec is None or rec == 0.5 else float(bool(did) == bool(rec))
        f = {**base, "answer": rec if rec is not None else NAN, "node_idx": float(list(A2_NODES).index(node)),
             "missing_info": float(len((step.get("reply") or {}).get("missing_information") or [])),
             "agreement": node_agreement(run, "A2", node)}
        out.append(("A2", f, label, {"visit": visit, "checkpoint": "T0", "node": node, "answer": step["answer"], "observed": did}))
    # PY-231: Agent 1 nodes at triage and at every processed checkpoint
    a1_points = [("T0", 0.0, run.get("agent1_t0"), a1_context(run, "agent1_t0"))] + [
        (c["checkpoint_id"], c["cutoff_time"], c.get("agent1_reassessment"), a1_context(c, "agent1_reassessment"))
        for c in processed(run)]
    labels = {fam: a1_condition(case, fam) for fam in ("R1", "R2", "R3", "R4")}
    for cp_id, t, a1run, ctx in a1_points:
        if not a1run:
            continue
        fb = {**features_at(case, t), **ctx, "t_cp": t}
        for step in a1run.get("trace") or []:
            fam = A1_FAMILIES.get(step.get("node"))
            if not fam or step.get("answer") is None:
                continue
            f = {**fb, "answer": A1_ANSWERS.get(step["answer"], NAN), "rule": 1.0 if step.get("decided_by") else 0.0,
                 "missing_info": float(len((step.get("reply") or {}).get("missing_information") or []))}
            out.append((fam, f, labels[fam], {"visit": visit, "checkpoint": cp_id, "node": step.get("node"), "answer": step["answer"]}))
        # a node RADAR did not ask at this point (e.g. no R3/R4 after "no infection"): no label, used only to give
        # the items that depend on it a number (answer unknown)
        asked = {A1_FAMILIES.get(st.get("node")) for st in a1run.get("trace") or []}
        for fam in ("R1", "R2", "R3", "R4"):
            if fam not in asked:
                f = {**fb, "answer": NAN, "rule": 0.0, "missing_info": NAN}
                out.append((fam, f, None, {"visit": visit, "checkpoint": cp_id, "node": None, "answer": None}))
    group = truth_group(truth)
    abx_t = first_abx_time(case)
    outcomes = truth.get("outcomes") or {}
    death = outcomes.get("dsp_mortality_inhospital") == 1
    # T0 disposition
    d0 = ((run.get("agent4_t0") or {}).get("result") or {})
    cps = [("T0", 0.0, None, d0, run.get("agent4_t0") or {})] + [
        (c["checkpoint_id"], c["cutoff_time"], c, ((c.get("agent4") or {}).get("result") or {}), c.get("agent4") or {}) for c in processed(run)]
    for cp_id, t, cp, a4res, a4run in cps:
        ctx = a1_context(cp, "agent1_reassessment") if cp else a1_context(run, "agent1_t0")
        if cp and math.isnan(ctx["tier_rank"]):
            ctx = a1_context(run, "agent1_t0")
        fbase = {**features_at(case, t), **ctx, "t_cp": t, "sofa_resulted": sofa_resulted(cp) if cp else NAN}
        # A3 TX1
        if cp:
            a3 = cp.get("agent3") or {}
            tx1 = ((((a3.get("result") or {}).get("treatment_plan") or {}).get("antimicrobial_timing") or {}).get("decision"))
            if tx1 in TX1_ANSWERS and a3.get("status") == "complete":
                expected = tx1_expected(group)
                label = None
                if expected:
                    ok = tx1 in expected
                    if ok and tx1 in ABX_GIVEN:
                        limit = HORIZON if abx_window == 6 else t + (1.0 if tx1 == "within_1h" else 3.0)
                        ok = abx_t is not None and abx_t <= limit
                    label = float(ok)
                step = next((s for s in a3.get("trace") or [] if s.get("node") == "TX1"), {})
                f = {**fbase, "answer": float(TX1_ANSWERS[tx1]),
                     "missing_info": float(len((step.get("reply") or {}).get("missing_information") or [])),
                     "agreement": node_agreement(run, "A3", "TX1")}
                out.append(("A3", f, label, {"visit": visit, "checkpoint": cp_id, "node": "TX1", "answer": tx1, "clinician_abx_h": abx_t}))
        # A4
        disp = a4res.get("disposition")
        if disp in DISPO:
            icu = derive_decision_icu_transfer_12h(t, outcomes)
            ref_key = next((k for k in ("dsp_icu_transfer_12h", "dsp_icu") if outcomes.get(k) in (0, 1)), None)
            if ref_key:
                # PY-228 (Yana, 2026-12-03): only the ICU level matters; correct = ICU / not ICU agrees with the record
                label = float((disp == "ICU") == (outcomes[ref_key] == 1))
            elif death:
                label = 0.0 if disp != "ICU" else 1.0
            elif icu["status"] == "available":
                event = bool(icu["event"]) or outcomes.get("dsp_critical") == 1
                label = float(not event) if disp != "ICU" else float(event)
            else:
                label = None
            p_icu = risk_floor.risk_at(case, t, env="RADAR_ICU_MODEL")   # PY-228: None when not configured
            f = {**fbase, "answer": float(DISPO[disp]), "p_icu": p_icu[0] if p_icu else NAN,
                 # PY-228: how much the ICU model agrees with this level (p if ICU, 1 - p otherwise)
                 "p_icu_agrees": (p_icu[0] if disp == "ICU" else 1 - p_icu[0]) if p_icu else NAN,
                 "missing_info": float(len(a4res.get("missing_information") or [])),
                 "agreement": agreement(run, "A4_disposition") if cp_id == run.get("disposition_checkpoint") else NAN}
            out.append(("A4", f, label, {"visit": visit, "checkpoint": cp_id, "node": "disposition", "answer": disp,
                                         "icu_after_decision": icu.get("event"), "death": death}))
    return out


def to_matrix(rows, columns=None):
    columns = columns or sorted({k for _, f, _, _ in rows for k in f})
    X = np.array([[float(f.get(c, NAN)) if f.get(c) is not None else NAN for c in columns] for _, f, _, _ in rows])
    return X, columns


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi) if hi < 1 else (p >= lo) & (p <= hi)
        if m.any():
            total += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(total)


def fit(pairs, out, abx_window):
    coverage = load_coverage()
    rows = []
    for spec in pairs:
        run, cases = load_pair(spec)
        for r in run.get("results") or []:
            if r.get("status") == "runner_error" or r.get("case_id") not in cases:
                continue
            for fam, f, label, desc in rows_for(r, cases[r["case_id"]], coverage, abx_window):
                # PY-228: surrogate ids repeat across case files; keep visits of different files apart
                rows.append((fam, f, label, {**desc, "visit": f"{spec}:{desc['visit']}"}))
    report, bundle = {}, {"abx_window": abx_window, "models": {}, "columns": {}, "note": "display pilot; retrain on the 1,500-visit runs"}
    for fam in ("A2", "A3", "A4", "R1", "R2", "R3", "R4"):
        sel = [x for x in rows if x[0] == fam and x[2] is not None]
        y = np.array([x[2] for x in sel])
        n, pos = len(sel), int(y.sum()) if len(sel) else 0
        if n < 20 or pos < 5 or n - pos < 5:
            report[fam] = {"n": n, "positives": pos, "status": "too few labelled rows to fit"}
            continue
        X, cols = to_matrix(sel)
        if fam == "A4" and "p_icu_agrees" in cols and not np.isnan(X[:, cols.index("p_icu_agrees")]).any():
            # PY-228: few rows per visit; a one-feature logistic calibration of the ICU model's agreement is more
            # stable than boosting over all features
            cols = ["p_icu_agrees"]
            X = X[:, [to_matrix(sel)[1].index("p_icu_agrees")]]
        groups = np.array([x[3]["visit"] for x in sel])    # the same visit never sits in both train and test
        p = np.zeros(n)
        folds = min(5, pos, n - pos, len(set(groups)))
        make = (lambda: LogisticRegression(max_iter=1000)) if cols == ["p_icu_agrees"] else (lambda: HistGradientBoostingClassifier(**PARAMS))
        for tr, te in StratifiedGroupKFold(folds, shuffle=True, random_state=7).split(X, y, groups):
            p[te] = make().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        report[fam] = {"n": n, "visits": len(set(groups)), "positives": pos, "cv_folds": folds, "auroc": round(float(roc_auc_score(y, p)), 3),
                       "brier": round(float(brier_score_loss(y, p)), 3), "ece": round(ece(y, p), 3),
                       "base_rate": round(float(y.mean()), 3)}
        bundle["models"][fam] = make().fit(X, y)
        bundle["columns"][fam] = cols
    import sklearn
    icu = os.environ.get("RADAR_ICU_MODEL")
    bundle["fitted"] = {"pairs": [" = ".join(pathlib.Path(x).name for x in spec.split("=", 1)) for spec in pairs],
                        "icu_model": pathlib.Path(icu).name if icu else None,
                        "versions": {"sklearn": sklearn.__version__, "numpy": np.__version__},
                        "date": datetime.date.today().isoformat()}
    report["fitted"] = bundle["fitted"]
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(out).write_bytes(pickle.dumps(bundle))
    report["unlabelled_rows"] = {fam: sum(1 for x in rows if x[0] == fam and x[2] is None) for fam in ("A2", "A3", "A4", "R1", "R2", "R3", "R4")}
    # PY-231: how often a definite Agent 1 answer was right, and the fitted confidence for those answers
    for fam in ("R1", "R2", "R3", "R4"):
        if fam not in bundle["models"]:
            continue
        sel = [x for x in rows if x[0] == fam and x[2] is not None and (x[3]["answer"] in A1_POSITIVE or x[3]["answer"] in A1_NEGATIVE)]
        if sel:
            right = [float((x[3]["answer"] in A1_POSITIVE) == bool(x[2])) for x in sel]
            report[fam]["definite_answers"] = len(sel)
            report[fam]["definite_right"] = round(sum(right) / len(right), 3)
    return report


def apply(model_path, spec, case_id):
    bundle = pickle.loads(pathlib.Path(model_path).read_bytes())
    run, cases = load_pair(spec)
    r = next(x for x in run["results"] if x["case_id"] == case_id)
    out = []
    for fam, f, label, desc in rows_for(r, cases[case_id], load_coverage(), bundle["abx_window"]):
        if fam not in bundle["models"]:
            out.append({**desc, "family": fam, "confidence": None, "note": "no model for this family"}); continue
        X, _ = to_matrix([(fam, f, label, desc)], bundle["columns"][fam])
        out.append({**desc, "family": fam, "confidence": round(float(bundle["models"][fam].predict_proba(X)[0, 1]), 3),
                    "label_if_known": label})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit"); f.add_argument("--pair", action="append", required=True); f.add_argument("--out", required=True)
    f.add_argument("--abx-window", type=int, choices=(0, 6), default=6, help="6 = 6 h after arrival (default); 0 = advised window after the checkpoint")
    a = sub.add_parser("apply"); a.add_argument("--model", required=True); a.add_argument("--pair", required=True)
    a.add_argument("--case-id", required=True); a.add_argument("--out")
    args = ap.parse_args(argv)
    if args.cmd == "fit":
        print(json.dumps(fit(args.pair, args.out, args.abx_window), indent=1))
    else:
        res = apply(args.model, args.pair, args.case_id)
        for x in res:
            print(f"  {x['checkpoint']:5s} {x['family']} {x['node']:12s} {str(x['answer']):18s} confidence {x['confidence']}  label {x.get('label_if_known')}")
        if args.out:
            pathlib.Path(args.out).write_text(json.dumps(res, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
