#!/usr/bin/env python3
"""Fit the risk-model safety floor for one site (PY-191). Aggregates only.

  python -m riskmodel.fit_floor --train <site 1500 file> --holdout <site 100 file> --out RADAR_output/riskmodel/mimic.pkl

One gradient-boosted model per time point (0, 0.5, 1, 3, 6 h), trained on the 1,500 visits minus the
held-out evaluation visits. The threshold is the score that reaches 90% sensitivity for Sepsis-3 in 5-fold
cross-validated predictions on the training visits. The pickle holds models, thresholds and feature
columns (patient-derived: keep it under RADAR_output). Prints sensitivity / specificity at the threshold on
the training CV and on the held-out visits.

PY-220: --target suspected_infection fits the infection model used by the antimicrobial rules (same features,
same times; threshold at --sensitivity, default 0.95, of suspected infection), e.g.
  python -m riskmodel.fit_floor --target suspected_infection --sensitivity 0.95 --train <1500 file> \
      --holdout <100 file> --out RADAR_output/riskmodel/infection_mimic_mac.pkl"""
from __future__ import annotations

import argparse
import pickle
import pathlib

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from radar.riskmodel.train_eval import TIMES, load, matrix, model

TARGET_SENSITIVITY = 0.90


def threshold_for(y, p, sens=TARGET_SENSITIVITY):
    pos = np.sort(p[y == 1])
    k = int(np.floor((1 - sens) * len(pos)))
    return float(pos[k]) if len(pos) else 0.5


def rates(y, p, thr):
    hit = p >= thr
    sens = (hit & (y == 1)).sum() / max(1, (y == 1).sum())
    spec = (~hit & (y == 0)).sum() / max(1, (y == 0).sum())
    return round(float(sens), 3), round(float(spec), 3)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--holdout", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target", default="sep3", help="sep3, suspected_infection, or an outcome such as "
                    "outcomes.dsp_icu_transfer_12h (MIMIC) / outcomes.dsp_icu (MC-MED) for the ICU model (PY-225)")
    ap.add_argument("--sensitivity", type=float, default=TARGET_SENSITIVITY)
    args = ap.parse_args(argv)
    hold = load(args.holdout)
    hold_ids = {c["case_id"] for c in hold}
    train = [c for c in load(args.train) if c["case_id"] not in hold_ids]
    import sklearn
    bundle = {"times": {}, "target": args.target, "target_sensitivity": args.sensitivity, "n_train": len(train),
              "excluded_holdout": len(hold_ids),
              "versions": {"sklearn": sklearn.__version__, "numpy": np.__version__}}
    for t in TIMES:
        X, y, cols = matrix(train, t, target=args.target)
        p = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=7).split(X, y):
            p[te] = model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        thr = threshold_for(y, p, args.sensitivity)
        final = model().fit(X, y)
        Xh, yh, _ = matrix(hold, t, cols, target=args.target)
        ph = final.predict_proba(Xh)[:, 1]
        bundle["times"][t] = {"model": final, "threshold": thr, "columns": cols}
        print(f"t={t}: train n={len(y)} CV AUROC {roc_auc_score(y, p):.3f} sens/spec at thr {rates(y, p, thr)}; "
              f"held-out n={len(yh)} AUROC {roc_auc_score(yh, ph):.3f} sens/spec {rates(yh, ph, thr)}", flush=True)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(pickle.dumps(bundle))
    print("saved", out.name)


if __name__ == "__main__":
    main()
