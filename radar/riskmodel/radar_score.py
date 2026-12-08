#!/usr/bin/env python3
"""RADAR sepsis score: one continuous probability per assessment (PY-227, asked by Yana 2026-12-03).

The four-level tier ties many patients, which lowers AUROC/AUPRC. The score combines, per time point, the structured
Sepsis-3 risk (risk_floor score, as a logit) with Agent 1's node answers (R1 infection evidence, R2 organ dysfunction,
R3 alternative ranking, R4 shock) and the shock concern, by logistic regression fitted on the development runs. It is
reported next to the tier (and can be shown on the card); it does not change the tier or any recommendation.

    python -m riskmodel.radar_score fit --runs RUN.json ... --cases CASES.json ... --out RADAR_output/riskmodel/radar_score.pkl
    python -m riskmodel.radar_score score --model ... --runs RUN.json --cases CASES.json     # AUROC/AUPRC per time

Counts and summary statistics only.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import pickle

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

TIMES = (0.0, 0.5, 1.0, 3.0, 6.0)
R3 = ("alternative_more_likely", "alternative_also_likely", "alternative_less_likely", "alternative_very_unlikely")


def features(a1_run: dict) -> list[float] | None:
    res = (a1_run or {}).get("result") or {}
    rf = res.get("risk_floor") or {}
    if "score" not in rf:
        return None
    p = min(max(float(rf["score"]), 1e-3), 0.999)
    ans = {s.get("node"): s.get("answer") for s in (a1_run or {}).get("trace") or [] if isinstance(s, dict)}
    r3 = ans.get("R3a") or ans.get("R3b")
    oh = lambda v, vals: [1.0 if v == x else 0.0 for x in vals]
    return ([math.log(p / (1 - p))] + oh(ans.get("R1"), ("yes", "no")) + oh(ans.get("R2"), ("yes", "no"))
            + oh(ans.get("R4"), ("yes",)) + oh(r3, R3) + [1.0 if res.get("shock_concern") else 0.0])


def assessments(run: dict):
    """(time, Agent 1 run) for triage and every processed checkpoint."""
    out = [(0.0, run.get("agent1_t0"))]
    for c in run.get("checkpoints") or []:
        if str(c.get("checkpoint_status", "")).startswith("processed") and c.get("agent1_reassessment"):
            out.append((float(c.get("cutoff_time") or 0.0), c["agent1_reassessment"]))
    return out


def latest(run: dict, t: float):
    xs = [a for when, a in assessments(run) if when <= t + 1e-9]
    return xs[-1] if xs else None


def table(run_paths, case_paths):
    truth = {}
    for p in case_paths:
        data = json.loads(pathlib.Path(p).read_text(encoding="utf-8"))
        for c in data["cases"] if isinstance(data, dict) else data:
            truth[c["case_id"]] = 1 if ((c.get("evaluation_only") or {}).get("truth") or {}).get("sep3") else 0
    rows = {t: ([], []) for t in TIMES}
    for p in run_paths:
        for r in json.loads(pathlib.Path(p).read_text(encoding="utf-8"))["results"]:
            if r.get("case_id") not in truth:
                continue
            for t in TIMES:
                f = features(latest(r, t))
                if f is not None:
                    rows[t][0].append(f)
                    rows[t][1].append(truth[r["case_id"]])
    return {t: (np.array(x), np.array(y)) for t, (x, y) in rows.items() if x}


def fit(run_paths, case_paths, out):
    data = table(run_paths, case_paths)
    bundle, report = {"times": {}}, {}
    for t, (X, y) in data.items():
        p = np.zeros(len(y))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=7).split(X, y):
            p[b] = LogisticRegression(max_iter=2000).fit(X[a], y[a]).predict_proba(X[b])[:, 1]
        bundle["times"][t] = LogisticRegression(max_iter=2000).fit(X, y)
        report[t] = {"n": int(len(y)), "sepsis3": int(y.sum()), "cv_auroc": round(float(roc_auc_score(y, p)), 3),
                     "cv_auprc": round(float(average_precision_score(y, p)), 3)}
    pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(out).write_bytes(pickle.dumps(bundle))
    return report


def score(model, a1_run, t: float):
    """The RADAR sepsis score of one Agent 1 assessment at time t, or None."""
    f = features(a1_run)
    if f is None:
        return None
    key = max([k for k in model["times"] if k <= t + 1e-9] or [min(model["times"])])
    return float(model["times"][key].predict_proba(np.array([f]))[0, 1])


def evaluate(model_path, run_paths, case_paths):
    model = pickle.loads(pathlib.Path(model_path).read_bytes())
    out = {}
    for t, (X, y) in table(run_paths, case_paths).items():
        key = max([k for k in model["times"] if k <= t + 1e-9] or [min(model["times"])])
        p = model["times"][key].predict_proba(X)[:, 1]
        out[t] = {"n": int(len(y)), "auroc": round(float(roc_auc_score(y, p)), 3),
                  "auprc": round(float(average_precision_score(y, p)), 3)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit"); f.add_argument("--runs", nargs="+", required=True)
    f.add_argument("--cases", nargs="+", required=True); f.add_argument("--out", required=True)
    s = sub.add_parser("score"); s.add_argument("--model", required=True); s.add_argument("--runs", nargs="+", required=True)
    s.add_argument("--cases", nargs="+", required=True)
    a = ap.parse_args(argv)
    res = fit(a.runs, a.cases, a.out) if a.cmd == "fit" else evaluate(a.model, a.runs, a.cases)
    for t, v in res.items():
        print(f"t={t:g} h", v)


if __name__ == "__main__":
    main()
