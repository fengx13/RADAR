"""Features available at time t (hours since ED arrival) from a longitudinal case, without any outcome.

Only what a deployed system could see at t: triage data, prior history, vital signs visible by t and
laboratory results available by t (result_available_time <= t). Clinician orders (which tests were
ordered, antimicrobials given) are left out on purpose, so the model does not copy the clinicians it is
compared with. Missing values stay NaN (the gradient-boosting model handles them)."""
from __future__ import annotations

import math
import re

from radar.common.integration_schema import _time_key
from radar.pipeline.event_visibility import event_visible_at

NAN = float("nan")
LABS = ["wbc", "serum_lactate", "creatinine", "bun", "platelets", "bicarbonate", "anion_gap", "glucose",
        "sodium", "potassium", "hemoglobin", "bilirubin_total", "inr", "lab_neutrophils", "lab_lymphocytes",
        "lab_absolute_neutrophil_count", "lab_absolute_lymphocyte_count", "troponin_t", "lab_chloride",
        "lab_estimated_gfr_mdrd_equation", "lab_c_reactive_protein", "lab_procalcitonin", "lab_albumin"]
UA = ["lab_leukocytes", "lab_nitrite"]
CC = {"cc_fever": r"fever|febrile|chill|rigor", "cc_resp": r"cough|dyspn|sob|short(ness)? of breath|pneum|resp",
      "cc_urinary": r"urin|dysuria|uti|flank|hematuria", "cc_abdo": r"abd|nausea|vomit|diarr",
      "cc_neuro": r"altered|confus|ams|letharg|weak|syncope|unrespons|mental",
      "cc_skin": r"cellulitis|wound|abscess|rash|swelling|redness", "cc_infection": r"infect|sepsis|septic",
      "cc_cardiac": r"chest pain|palpit|cardiac", "cc_trauma": r"fall|trauma|injur|mvc|fracture",
      "cc_hypotension": r"hypotens|low (bp|blood pressure)", "cc_od": r"overdose|ingest|etoh|intox|withdraw"}
COMORB = {"cm_diabetes": r"diabet", "cm_cancer": r"cancer|malign|neoplasm|lymphoma|leuk",
          "cm_renal": r"renal|kidney|ckd|dialysis|esrd", "cm_lung": r"copd|asthma|pulmonary",
          "cm_heart": r"heart failure|chf|cardiomyop", "cm_immuno": r"immun|hiv|transplant|steroid",
          "cm_liver": r"cirrho|liver|hepat"}
VITALS = ["heart_rate", "resp_rate", "spo2", "sbp", "dbp", "temperature_C", "map"]


def num(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else NAN
    except (TypeError, ValueError):
        return NAN


def positive(x):
    if x is None:
        return NAN
    s = str(x).lower()
    if re.search(r"neg|none|not seen|^0$", s):
        return 0.0
    return 1.0 if re.search(r"pos|\+|small|moderate|large|trace|[1-9]", s) else NAN


def text_flags(text, patterns):
    t = (text or "").lower()
    return {k: float(bool(re.search(p, t))) for k, p in patterns.items()}


def features_at(case: dict, t: float) -> dict:
    s = case.get("t0_state") or {}
    # Legacy triage is an arrival snapshot; explicit source clocks take precedence.
    triage = {"measurement_time": 0.0, **(s.get("triage_vitals") or {})}
    tv = triage if event_visible_at(triage, "measurement_time", t) else {}
    f = {"t": t, "age": num(s.get("age")), "male": 1.0 if str(s.get("sex", "")).upper().startswith("M") else 0.0,
         "ambulance": 1.0 if re.search(r"ambul|ems|helicopter", str(s.get("arrival_transport", "")).lower()) else 0.0,
         "esi": num(s.get("nurse_esi"))}
    for v in VITALS:
        f[f"triage_{v}"] = num(tv.get(v))
    if math.isnan(f["triage_map"]) and not math.isnan(f["triage_sbp"]) and not math.isnan(f["triage_dbp"]):
        f["triage_map"] = (f["triage_sbp"] + 2 * f["triage_dbp"]) / 3
    cc = s.get("chief_complaint")
    f.update(text_flags(" ".join(cc) if isinstance(cc, list) else cc, CC))
    comorb = s.get("comorbidities") or []
    f["n_comorbidities"] = float(len(comorb))
    f.update(text_flags(" ".join(map(str, comorb)), COMORB))
    ph = s.get("prior_history") or {}
    f["prior_encounters"] = num(ph.get("previous_encounters_count"))
    f["n_home_meds"] = float(len(ph.get("home_medications") or []))
    for name, lab in (ph.get("baseline_labs") or {}).items():
        f[f"baseline_{name}"] = num((lab or {}).get("value"))
    # Visible vital signs: latest and worst, triage included.
    series = [tv] if tv else []
    series.extend(v for v in (case.get("longitudinal_events") or {}).get("vitals") or []
                  if isinstance(v, dict) and event_visible_at(v, "measurement_time", t))
    series.sort(key=lambda row: _time_key(row["measurement_time"])[1])
    for v in VITALS:
        vals = [num(x.get(v)) for x in series if not math.isnan(num(x.get(v)))]
        f[f"last_{v}"] = vals[-1] if vals else NAN
        if vals:
            f[f"max_{v}"], f[f"min_{v}"] = max(vals), min(vals)
        else:
            f[f"max_{v}"] = f[f"min_{v}"] = NAN
    f["n_vital_sets"] = float(len(series))
    # laboratory results available by t (first value per analyte)
    seen = {}
    for item in case.get("observed_workup") or []:
        name = item.get("item")
        avail = num(item.get("result_available_time"))
        if name in seen or math.isnan(avail) or avail > t + 1e-9:
            continue
        seen[name] = item
    for lab in LABS:
        f[f"lab_{lab}"] = num((seen.get(lab) or {}).get("value"))
    for lab in UA:
        item = seen.get(lab) or {}
        f[f"ua_{lab}"] = positive(item.get("value", item.get("result_summary")))
    f["n_labs_resulted"] = float(len(seen))
    # simple derived signs
    hr, rr, tc, sbp = f["max_heart_rate"], f["max_resp_rate"], f["max_temperature_C"], f["min_sbp"]
    f["sirs_vitals"] = float(sum([hr > 90, rr > 20, (tc > 38) or (f["min_temperature_C"] < 36)]))
    f["qsofa_vitals"] = float(sum([rr >= 22, sbp <= 100]))
    f["shock_index"] = hr / sbp if sbp and not math.isnan(sbp) and sbp > 0 else NAN
    return f
