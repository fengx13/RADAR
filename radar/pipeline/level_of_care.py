"""PY-211: Agent 4 disposition from rules + the MultiTask triage model (approved by Yana, 2026-11-10).

Mike (clinician review): ward/ICU decisions differ between hospitals, and a "Not yet" choice is needed.
Yana (2026-11-11): so RADAR gives three levels of care plus "not yet decided":
    discharge-level | observation-level (observation, monitored or general ward bed: which one is local
    practice; not every such patient is admitted) | ICU-level
"Not yet decided" is Agent 4 continuing the workup (no decision yet).
Agent 4's model still decides WHEN a disposition can be given (enough information, or continue the workup)
and writes the reasons; WHICH category is set here:
  1. Rules first: an ICU code gate in Agent 4 (D1 / D1_T0), an active ICU Tier A trigger (vasopressor,
     ventilation, MAP < 65 after 30 mL/kg, MAP < 65 with lactate >= 4, ...) -> ICU. A MAP < 65 without
     those (possible shock, PY-207) -> ICU-level care with a prompt to repeat the blood pressure; never
     ward or discharge while the MAP is < 65.
  2. Otherwise the MultiTask head (riskmodel/train_disposition.py, triage features): ICU if p(ICU) >=
     icu_threshold; discharge only if p(discharge) >= discharge_threshold; otherwise observation-level care
     (p(observation) + p(ward)).
Inside the pipeline the observation-level category keeps Agent 4's own observation or ward answer (the replay logic for
observation and ward stays as it was); a discharge answer from Agent 4 becomes ward.
Given at triage (estimate attached to the T0 result; it replaces the T0 category when Agent 4 decides at T0)
and at the final step, with what changed since triage. Agent 4's own category is kept as
`disposition_llm` and any disagreement is reported.

Active only when RADAR_DISPO_MODEL points to the model folder (decision.json + triage_predictions_*.json);
otherwise nothing changes. No torch at run time: predictions are looked up by case_id within one site, because
MIMIC and MC-MED reuse the same case_ids (e.g. S1_shock_01 exists at both sites). RADAR_DISPO_SITE (mimic or
mcmed; scripts/run_resumable.py sets it from --infile) picks the site's prediction files; without it the
module stops rather than risk using the other site's patient.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

CATEGORIES = ["discharge", "observation_level", "ICU"]
DISPLAY = {"discharge": "Discharge-level",
           "observation_level": "Observation-level care (observation, monitored or ward bed, as local practice)",
           "ICU": "ICU-level care"}
TERMINAL = {"discharge": "T_DISCHARGE", "observation": "T_OBSERVATION", "ward": "T_WARD", "ICU": "T_ICU"}
_CACHE: dict = {}
SITE_FILES = {"mimic": ("cohort", "phase0"), "mcmed": ("stanford",)}


def site_of(path: str) -> str | None:
    """mimic / mcmed from an input or run file name (cohort*, phase0* = MIMIC; stanford* = MC-MED)."""
    name = Path(str(path)).name
    for site, prefixes in SITE_FILES.items():
        if name.startswith(prefixes) or name.startswith(tuple(f"test_{x}" for x in prefixes)):
            return site
    return None


def _load():
    path = os.environ.get("RADAR_DISPO_MODEL")
    folder = Path(path).expanduser() if path else None
    if folder is None or not (folder / "decision.json").exists():
        return None
    site = (os.environ.get("RADAR_DISPO_SITE") or "").strip().lower()
    if site not in SITE_FILES:
        raise RuntimeError("RADAR_DISPO_SITE must be mimic or mcmed when RADAR_DISPO_MODEL is set "
                           "(case_ids repeat across sites)")
    if (_CACHE.get("folder"), _CACHE.get("site")) != (folder, site):
        decision = json.loads((folder / "decision.json").read_text(encoding="utf-8"))
        preds = {}
        for f in sorted(folder.glob("triage_predictions_*.json")):
            if not f.name[len("triage_predictions_"):].startswith(SITE_FILES[site]):
                continue
            for cid, p in json.loads(f.read_text(encoding="utf-8")).get("predictions", {}).items():
                if cid in preds and preds[cid] != p:
                    raise RuntimeError(f"conflicting triage predictions for one case_id within site {site}")
                preds[cid] = p
        _CACHE.clear()
        _CACHE.update(folder=folder, site=site, decision=decision, preds=preds)
    return _CACHE


def active() -> bool:
    return _load() is not None


def model_category(case_id: str):
    """(category, probabilities, reasons) from the triage model, or (None, None, []) without a prediction."""
    m = _load()
    if m is None or case_id not in m["preds"]:
        return None, None, []
    p, d = m["preds"][case_id], m["decision"]
    pct = lambda k: f"{100 * p.get(k, 0):.0f}%"
    if p.get("ICU", 0) >= d["icu_threshold"]:
        return "ICU", p, [f"Triage model: ICU probability {pct('ICU')} (threshold {100 * d['icu_threshold']:.0f}%)"]
    if p.get("discharge", 0) >= d.get("discharge_threshold", 1.0):
        return "discharge", p, [f"Triage model: discharge probability {pct('discharge')}"]
    hosp = 100 * (p.get("observation", 0) + p.get("ward", 0))
    return "observation_level", p, [f"Triage model: observation-level care {hosp:.0f}% (discharge {pct('discharge')}, below the "
                           f"{100 * d.get('discharge_threshold', 1.0):.0f}% needed to discharge)"]


def _map(vitals: dict):
    v = vitals or {}
    if v.get("map") is not None:
        return float(v["map"])
    if v.get("sbp") is not None and v.get("dbp") is not None:
        return (float(v["sbp"]) + 2 * float(v["dbp"])) / 3
    return None


def classify(case_id: str, decision_time: str, *, map_now=None, icu_triggers=(), code_gate_icu=False,
             previous: dict | None = None) -> dict:
    rule, reasons = None, []
    if code_gate_icu:
        rule, reasons = "ICU", ["Agent 4 ICU safety gate"]
    if icu_triggers:
        rule = "ICU"
        reasons += [f"ICU trigger: {t}" for t in icu_triggers]
    if rule is None and map_now is not None and map_now < 65:
        rule, reasons = "ICU", [f"MAP {map_now:.0f} < 65 (possible shock): ICU-level care; repeat the blood "
                                "pressure with a correctly sized cuff"]
    cat, probs, model_reasons = model_category(case_id)
    category = rule or cat
    out = {"decision_time": decision_time, "category": category, "display": DISPLAY.get(category, "Not yet decided"),
           "decided_by": "rules" if rule else ("triage_model" if cat else "none"),
           "rule_reasons": reasons, "model_category": cat, "model_reasons": model_reasons,
           "model_probabilities": probs, "map": None if map_now is None else round(map_now, 1)}
    if previous is not None:
        changed = []
        if previous.get("category") != category:
            changed.append(f"{DISPLAY.get(previous.get('category'), 'Not yet decided')} at triage -> "
                           f"{DISPLAY.get(category, 'Not yet decided')} now")
        changed += [f"New: {r}" for r in reasons if r not in (previous.get("rule_reasons") or [])]
        changed += [f"Resolved: {r}" for r in previous.get("rule_reasons") or [] if r not in reasons]
        out["changed_since_triage"] = changed or ["No change since triage"]
    return out


def _gate_said_icu(run: dict, node: str) -> bool:
    return any(isinstance(s, dict) and s.get("node") == node and s.get("answer") == "yes"
               for s in (run or {}).get("trace") or [])


NO_FIT = "discharge_not_supported_without_alternative_disposition"


def _override(run: dict, info: dict):
    """Set the category when Agent 4 decided. Also when Agent 4 answered every node but found no category
    (D2 not ward, D3 not observation, D4 not safe to discharge: abstain NO_FIT); then a discharge-level
    estimate becomes observation-level, since Agent 4 judged discharge unsafe (PY-215). Any other abstention
    or "continue the workup" stays "not yet decided"; the estimate is still attached."""
    res = run.get("result") if isinstance(run, dict) else None
    if not isinstance(res, dict) or info["category"] is None:
        return
    if res.get("status") == "abstain" and res.get("abstain_reason") == NO_FIT:
        if info["category"] == "discharge":
            info["category"] = "observation_level"
            info["display"] = DISPLAY["observation_level"]
            info["rule_reasons"] = info["rule_reasons"] + ["Agent 4 judged discharge unsafe"]
        res["status"] = "decision"
        res["abstain_resolved"] = NO_FIT
        res["disposition"] = None
    elif res.get("status") != "decision":
        info["decision_status"] = "not_yet_decided"
        return
    llm = res.get("disposition")
    cat = info["category"]
    internal = (llm if llm in ("observation", "ward") else "ward") if cat == "observation_level" else cat
    res["disposition_llm"] = llm
    res["disposition"] = internal
    llm_level = "observation_level" if llm in ("observation", "ward") else llm
    if llm_level != cat:
        res["disposition_disagreement"] = (f"Agent 4 model answer {llm}; rules + triage model "
                                           f"{DISPLAY[cat]} ({info['decided_by']})")
    if internal != llm:
        run["terminal_llm"] = run.get("terminal")
        run["terminal"] = TERMINAL[internal]


def apply_t0(a4_t0_run: dict, t0_payload: dict) -> dict:
    """Attach the triage estimate; replace the category when Agent 4 decided at T0. No-op without a model."""
    if not active() or not isinstance(a4_t0_run, dict):
        return a4_t0_run
    vitals = ((t0_payload or {}).get("t0_state") or {}).get("triage_vitals") or {}
    info = classify(t0_payload.get("case_id"), "T0", map_now=_map(vitals),
                    code_gate_icu=_gate_said_icu(a4_t0_run, "D1_T0"))
    if not isinstance(a4_t0_run.get("result"), dict):
        return a4_t0_run
    a4_t0_run["result"]["level_of_care"] = info
    _override(a4_t0_run, info)
    return a4_t0_run


def apply_checkpoint(a4_run: dict, payload: dict, a4_t0_run: dict | None) -> dict:
    """Final-step category from the latest data in the Agent 4 payload. No-op without a model."""
    if not active() or not isinstance(a4_run, dict):
        return a4_run
    from radar.agents.agent4_safety import evaluate_icu_triggers
    from radar.agents.run_agent4 import normalize_payload
    norm = normalize_payload(payload)
    trig = evaluate_icu_triggers(norm)
    ids = [t["id"] for t in trig.get("tier_a_triggers") or []]
    vitals = (norm.get("patient_state") or {}).get("vitals") or {}
    previous = (((a4_t0_run or {}).get("result") or {}).get("level_of_care"))
    info = classify(payload.get("case_id"), payload.get("decision_time") or payload.get("checkpoint_id") or "final",
                    map_now=_map(vitals), icu_triggers=ids, code_gate_icu=_gate_said_icu(a4_run, "D1"),
                    previous=previous)
    if not isinstance(a4_run.get("result"), dict):
        return a4_run
    a4_run["result"]["level_of_care"] = info
    _override(a4_run, info)
    return a4_run
