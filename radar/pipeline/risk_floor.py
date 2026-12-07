"""PY-191: structured risk model as a safety floor on the Agent 1 tier (approved by Yana, 2026-10-26).

When RADAR_RISK_MODEL points to a bundle from riskmodel/fit_floor.py, each Agent 1 result (T0 and every
checkpoint) gets the model's Sepsis-3 risk at that time from the information available by then. If the risk
is at or above the bundle's threshold (90% sensitivity on the training visits) and the tier is "unlikely",
the tier is raised to "possible" (with shock concern: possible with shock), using the graph's own wording.
The model never lowers a tier. The original tier and the score are kept in result["risk_floor"].
PY-216 (approved by Yana, 2026-11-18): at triage the floor works as before. At a checkpoint, when Agent 1
answered R1 (evidence to suspect infection) "no", it raises only with a danger signal (latest MAP < 65 or a
vasopressor started), then to possible with shock concern; otherwise result["risk_floor"]["skipped"] says why.
PY-218 (asked by Yana, 2026-12-01): with assist=True (--risk-assist) the same model also works as an assistant
to the guideline graph, using only what is known at the time: (1) score >= HIGH_THRESHOLD and infection not
excluded (R1 not "no") and no alternative judged more likely -> at least probable (probable with shock when
shock concern is set); (2) score below the bundle threshold, tier possible without shock, and none of R1
(infection evidence), R2 (organ dysfunction), R4 (shock) answered "yes" -> unlikely, reassessed when results
arrive (PY-220: below ASSIST_LOW at that time, and R1 "yes" no longer blocks it); (3) otherwise the floor as above, except that it no longer raises a tier when Agent 1 judged an
alternative diagnosis more likely (R3). HIGH_THRESHOLD = 0.7 was read off the 600 development visits
(conf600; positive predictive value about 0.6-0.8 at every time point); the 200 evaluation visits were not used."""
from __future__ import annotations

import json
import math
import os
import pickle
from pathlib import Path

import numpy as np

from radar.common import paths
from radar.common.integration_schema import _time_key
from radar.pipeline.event_visibility import event_visible_at
from radar.riskmodel.features import features_at, num

_BUNDLE = {"path": None, "value": None}
_BUNDLES = {}
HIGH_THRESHOLD = 0.8   # PY-218 (0.7); PY-223: 0.8, fewer false "probable" (600 development visits)
ALT_BLOCK_MAX = 0.3    # PY-223: "alternative more likely" stops the floor only below this Sepsis-3 risk
# PY-220 (Yana, 2026-12-01): with assist, "possible" is lowered to "unlikely" below the score that keeps 95% of
# Sepsis-3 at each time (read off the 600 development visits), also when R1 is "yes"; the floor raises only from
# the same score up. The infection model (riskmodel.fit_floor --target suspected_infection, RADAR_INFECTION_MODEL)
# is scored alongside and used by the antimicrobial rules (agents/run_agent3.py INFECTION_LOW).
ASSIST_LOW = {0.0: 0.047, 0.5: 0.029, 1.0: 0.029, 3.0: 0.091, 6.0: 0.237}
GRAPH = json.loads((paths.GRAPH / "agent1_decision_graph.json").read_text(encoding="utf-8"))


def bundle(env: str = "RADAR_RISK_MODEL"):
    if env != "RADAR_RISK_MODEL":
        path = os.environ.get(env)
        if not path:
            return None
        if path not in _BUNDLES:
            _BUNDLES[path] = _read_bundle(path)
        return _BUNDLES[path]
    path = os.environ.get("RADAR_RISK_MODEL")
    if not path:
        return None
    if _BUNDLE["path"] != path:
        try:
            value = pickle.loads(Path(path).read_bytes())
        except Exception as exc:   # a bundle pickled by another numpy/scikit-learn cannot be read
            raise RuntimeError(f"risk_model_unreadable:{type(exc).__name__}: refit it on this computer with "
                               "python -m riskmodel.fit_floor") from None
        import sklearn
        made = value.get("versions") or {}
        if made and (made.get("sklearn"), made.get("numpy")) != (sklearn.__version__, np.__version__):
            raise RuntimeError(f"risk_model_version_mismatch: fitted with {made}, running scikit-learn "
                               f"{sklearn.__version__} / numpy {np.__version__}; refit on this computer")
        _BUNDLE.update(path=path, value=value)
    return _BUNDLE["value"]


def _read_bundle(path):
    try:
        value = pickle.loads(Path(path).read_bytes())
    except Exception as exc:
        raise RuntimeError(f"risk_model_unreadable:{type(exc).__name__}: refit it on this computer") from None
    import sklearn
    made = value.get("versions") or {}
    if made and (made.get("sklearn"), made.get("numpy")) != (sklearn.__version__, np.__version__):
        raise RuntimeError(f"risk_model_version_mismatch: fitted with {made}; refit on this computer")
    return value


def infection_at(case: dict, t: float):
    """PY-220: (score, threshold, model time) of the suspected-infection model, or None when not configured."""
    return risk_at(case, t, env="RADAR_INFECTION_MODEL")


def risk_at(case: dict, t: float, env: str = "RADAR_RISK_MODEL"):
    b = bundle(env)
    if b is None:
        return None
    times = sorted(b["times"])
    key = max([x for x in times if x <= t + 1e-9] or [times[0]])
    entry = b["times"][key]
    f = features_at(case, t)
    x = np.array([[f.get(c, np.nan) for c in entry["columns"]]], dtype=float)
    return float(entry["model"].predict_proba(x)[0, 1]), float(entry["threshold"]), key


def infection_evidence(a1_run: dict):
    """Agent 1's answer at R1 (evidence to suspect infection) in this run, or None."""
    for step in (a1_run or {}).get("trace") or []:
        if isinstance(step, dict) and step.get("node") == "R1":
            return step.get("answer")
    return None


def danger_signals(case: dict, t: float) -> list[str]:
    """PY-216: latest visible MAP < 65 or a visible vasopressor start."""
    out = []
    le = (case or {}).get("longitudinal_events") or {}
    maps = []
    for row in le.get("vitals") or []:
        if not isinstance(row, dict) or not event_visible_at(row, "measurement_time", t):
            continue
        m = num(row.get("map"))
        if math.isnan(m):
            # A derived MAP needs both pressures from this measurement.
            m = (num(row.get("sbp")) + 2 * num(row.get("dbp"))) / 3
        if math.isfinite(m):
            maps.append((_time_key(row["measurement_time"])[1], m))
    if maps and max(maps, key=lambda pair: pair[0])[1] < 65:
        out.append("map_below_65")
    pressors = list(le.get("vasopressors") or []) + list(((case or {}).get("observed_treatment") or {}).get("vasopressors") or [])
    if any(isinstance(v, dict) and event_visible_at(v, "start_time", t)
           for v in pressors):
        out.append("vasopressor")
    return out


def answers(a1_run: dict) -> dict:
    """Agent 1's answer per node in this run (R1, R2, R3a/R3b, R4)."""
    return {step.get("node"): step.get("answer") for step in (a1_run or {}).get("trace") or []
            if isinstance(step, dict) and step.get("node")}


def _set_terminal(res: dict, name: str) -> None:
    terminal = GRAPH["terminals"][name]
    res.update(tier=terminal["tier"], table3_verbatim=terminal["table3_verbatim"], downstream=terminal["downstream"])


def apply(a1_run: dict, case: dict, t: float, assist: bool = False) -> dict:
    """Mutates and returns a1_run; no-op when no bundle is configured or Agent 1 abstained."""
    res = (a1_run or {}).get("result")
    scored = risk_at(case, t) if isinstance(res, dict) else None
    if scored is None or res.get("tier") == "abstained":
        return a1_run
    score, threshold, model_time = scored
    floor = {"score": round(score, 4), "threshold": round(threshold, 4), "model_time": model_time,
             "time": t, "applied": False, "tier_before": res.get("tier")}
    r1 = infection_evidence(a1_run)
    ans = answers(a1_run)
    alternative_more_likely = "alternative_more_likely" in (ans.get("R3a"), ans.get("R3b"))
    danger = danger_signals(case, t) if t and t > 0 else []
    if assist:
        floor["assist"] = True
        floor["high_threshold"] = HIGH_THRESHOLD
        low = ASSIST_LOW.get(model_time, threshold)
        floor["low_threshold"] = low
        threshold = max(threshold, low)          # PY-220: the floor raises only from the same score up
        inf = infection_at(case, t)
        if inf is not None:
            res["infection_model"] = {"score": round(inf[0], 4), "threshold": round(inf[1], 4), "model_time": inf[2]}
        shock = bool(res.get("shock_concern"))
        if (score >= HIGH_THRESHOLD and r1 != "no" and not alternative_more_likely
                and res.get("tier") in ("unlikely_sepsis", "possible_sepsis")):
            _set_terminal(res, "T_PROBABLE_SHOCK" if shock else "T_PROBABLE")
            res["shock_concern"] = shock
            floor.update(applied=True, action="raised_to_probable")
            res["risk_floor"] = floor
            return a1_run
        if (score < low and res.get("tier") == "possible_sepsis" and not shock
                and ans.get("R2") != "yes" and ans.get("R4") != "yes"):   # PY-220: R1 "yes" no longer blocks
            _set_terminal(res, "T_UNLIKELY")
            floor.update(applied=True, action="lowered_to_unlikely")
            res["risk_floor"] = floor
            return a1_run
        if score >= threshold and res.get("tier") == "unlikely_sepsis" and alternative_more_likely and score < ALT_BLOCK_MAX:
            floor["skipped"] = "alternative_more_likely"
            res["risk_floor"] = floor
            return a1_run
    if score >= threshold and res.get("tier") == "unlikely_sepsis" and r1 == "no" and t and t > 0 and not danger:
        # PY-216: at a checkpoint (results available), when Agent 1 found no evidence to suspect infection
        # (R1 "no") and there is no danger signal, the risk score alone does not raise the tier.
        floor["skipped"] = "no_infection_evidence"
    elif score >= threshold and res.get("tier") == "unlikely_sepsis":
        shock = bool(res.get("shock_concern")) or bool(danger and r1 == "no")
        _set_terminal(res, "T_POSSIBLE_SHOCK" if shock else "T_POSSIBLE")
        if shock and not res.get("shock_concern"):
            res["shock_concern"] = True   # PY-216: raised because of hypotension or a vasopressor
        floor["applied"] = True
        if assist:
            floor["action"] = "raised_to_possible"
        if danger and r1 == "no":
            floor["danger_signals"] = danger
    res["risk_floor"] = floor
    return a1_run
