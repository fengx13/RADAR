#!/usr/bin/env python3
"""Train and evaluate the structured sepsis risk model (aggregates only, no patient rows).

  python -m riskmodel.train_eval --mimic <cohort1500 file> --mcmed <stanford1500 file> [--out report.json]

For each time point (0, 0.5, 1, 3, 6 h): 5-fold cross-validated AUROC within each site, and external
AUROC trained on one site and tested on the other, next to NEWS, qSOFA and ESRP from the case files.
Model: scikit-learn HistGradientBoostingClassifier (gradient-boosted trees, handles missing values)."""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold

from radar.riskmodel.features import features_at

TIMES = [0.0, 0.5, 1.0, 3.0, 6.0]
PARAMS = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=1.0,
              min_samples_leaf=20, random_state=7)


def load(path):
    data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    return data["cases"] if isinstance(data, dict) else data


def matrix(cases, t, columns=None, target="sep3"):
    """target: "sep3" (risk floor) or "suspected_infection" (PY-220 infection model)."""
    rows = [features_at(c, t) for c in cases]
    columns = columns or sorted({k for r in rows for k in r})
    X = np.array([[r.get(k, np.nan) for k in columns] for r in rows], dtype=float)
    def value(c):
        v = (c.get("evaluation_only") or {}).get("truth", {})
        for part in target.split("."):            # PY-225: "outcomes.dsp_icu" etc.
            v = v.get(part) if isinstance(v, dict) else None
        return v
    y = np.array([1 if value(c) in (1, True) else 0 for c in cases])
    return X, y, columns


def model():
    return HistGradientBoostingClassifier(**PARAMS)


def cv_auc(X, y):
    p = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=7).split(X, y):
        p[te] = model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return round(roc_auc_score(y, p), 3), round(average_precision_score(y, p), 3)


def score_auc(cases, key):
    pairs = [((c["evaluation_only"]["truth"].get(key)), c["evaluation_only"]["truth"].get("sep3") == 1) for c in cases]
    pairs = [(s, y) for s, y in pairs if isinstance(s, (int, float))]
    return round(roc_auc_score([y for _, y in pairs], [s for s, _ in pairs]), 3) if pairs else None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mimic", required=True)
    ap.add_argument("--mcmed", required=True)
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    sites = {"mimic": load(args.mimic), "mcmed": load(args.mcmed)}
    report = {"n": {k: len(v) for k, v in sites.items()},
              "sep3": {k: sum(c["evaluation_only"]["truth"].get("sep3") == 1 for c in v) for k, v in sites.items()},
              "triage_scores_auroc": {k: {s: score_auc(v, s) for s in ("score_NEWS", "score_qSOFA", "score_ESRP")}
                                      for k, v in sites.items()},
              "by_time": {}}
    for t in TIMES:
        row = {}
        mats = {k: matrix(v, t) for k, v in sites.items()}
        for k, (X, y, cols) in mats.items():
            row[f"cv_{k}_auroc_auprc"] = cv_auc(X, y)
        for a, b in (("mimic", "mcmed"), ("mcmed", "mimic")):
            Xa, ya, cols = mats[a]
            Xb, yb, _ = matrix(sites[b], t, cols)
            p = model().fit(Xa, ya).predict_proba(Xb)[:, 1]
            row[f"train_{a}_test_{b}_auroc"] = round(roc_auc_score(yb, p), 3)
        report["by_time"][str(t)] = row
        print(t, row, flush=True)
    print("triage scores", report["triage_scores_auroc"])
    if args.out:
        pathlib.Path(args.out).write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
