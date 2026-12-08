#!/usr/bin/env python3
"""PY-199 nodes against what the department actually did within 6 h of arrival. Aggregate only.

Agent 2 (T0 plan): W5 sepsis blood test panel, W3a urinalysis, W3b chest radiography, recommended vs
observed (2 x 2 table, agreement). Agent 3, at the first checkpoint where each conditional node was asked:
  TX5  MDR coverage (MRSA or antipseudomonal agent) and anaerobic coverage vs the antimicrobials given,
       classified with evaluation/reference/antimicrobial_coverage.json; also any antifungal given;
  TX6  balanced crystalloid vs saline vs the fluid product given (MC-MED only; MIMIC records no product);
  TX7  vasopressin added vs vasopressin given;
  TX8  corticosteroids vs hydrocortisone given (other steroids reported separately: often other indications);
  TX9  source control: no observed record; counts only (clinician review);
  TX10 repeat lactate vs a repeat lactate measured.
The coverage map is a provisional default until a clinician signs it off (its status is copied to the output).

    python -m evaluation.score_new_nodes --site mimic --run RADAR_output/<run>.json [--cases-suffix _v6] [--out results/x]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re

from radar.common import paths
from radar.evaluation.stats import wilson

CASES = {"mimic": "MIMIC/cohort100_longitudinal_cases{s}.json", "mcmed": "Stanford/stanford100_longitudinal_cases{s}.json"}
COVERAGE = pathlib.Path(__file__).resolve().parent / "reference" / "antimicrobial_coverage.json"
HORIZON = 6.0
CXR = re.compile(r"\b(chest \((portable|pa|ap)|chest radiograph|xr chest|chest x-?ray|cxr|portable chest)", re.I)


def load_coverage(path=COVERAGE):
    return json.loads(pathlib.Path(path).read_text(encoding="utf-8"))


def classify(name, coverage):
    low = (name or "").lower()
    for entry in coverage["entries"]:
        if entry["match"] in low:
            return entry
    return None


def _within(t):
    return t is None or t <= HORIZON


def observed(case, coverage):
    """What was done within the horizon, from the case's observed workup and treatment records."""
    work = [w for w in case.get("observed_workup") or [] if _within(w.get("sample_time"))]
    names = {w.get("item") for w in work}
    images = [w for w in work if w.get("result_kind") == "imaging"]
    ot = case.get("observed_treatment") or {}
    abx = [x for x in ot.get("antimicrobials") or [] if _within(x.get("administration_time", x.get("event_time")))]
    classes = [classify(x.get("agent") or x.get("medication"), coverage) for x in abx]
    systemic = [c for c in classes if c and not c.get("exclude")]
    fluids = [(f.get("product") or "").lower() for f in ot.get("fluids") or [] if _within(f.get("event_time"))]
    meds = [(m.get("medication") or "").lower() for m in ot.get("other_medications") or [] if _within(m.get("event_time"))]
    pressors = [(v.get("medication") or v.get("agent") or "").lower() for v in ot.get("vasopressors") or []
                if _within(v.get("event_time", v.get("administration_time")))]
    if any(re.search(r"\blr\b|lactated|plasma-?lyte", f) for f in fluids):
        fluid = "balanced_crystalloid"
    elif any(re.search(r"\bns\b|sodium chloride|saline", f) for f in fluids):
        fluid = "saline"
    else:
        fluid = None if not fluids else "unspecified"
    return {
        "sepsis_lab_panel": bool(names & {"wbc", "platelets", "hemoglobin"}) and "creatinine" in names,
        "urinalysis": "urinalysis" in names,
        "chest_xray": any(CXR.search((w.get("result_summary") or "")[:300]) for w in images),
        "antimicrobials_given": bool(systemic),
        "mdr": any(c.get("mrsa") or c.get("antipseudomonal") for c in systemic) if systemic else None,
        "anaerobes": any(c.get("anaerobic") for c in systemic) if systemic else None,
        "antifungal": any(c and c.get("antifungal") for c in classes),
        "fluid": fluid,
        "vasopressin": any("vasopressin" in p for p in pressors),
        "hydrocortisone": any("hydrocortisone" in m for m in meds),
        "other_steroid": any(s in m for m in meds for s in ("methylprednisolone", "dexamethasone", "prednisone")),
        "repeat_lactate": any(w.get("result_kind") == "repeat_lactate" for w in work),
    }


def first_asked(run, field):
    for cp in run.get("checkpoints") or []:
        p = (((cp.get("agent3") or {}).get("result") or {}).get("treatment_plan") or {}).get(field)
        if p and p.get("decision") not in (None, "not_asked"):
            return p
    return None


def table(pairs):
    """pairs of (recommended: bool, observed: bool) -> 2 x 2 counts and agreement with Wilson CI."""
    pairs = [(r, o) for r, o in pairs if r is not None and o is not None]
    t = {"both": sum(r and o for r, o in pairs), "recommended_only": sum(r and not o for r, o in pairs),
         "observed_only": sum(o and not r for r, o in pairs), "neither": sum(not r and not o for r, o in pairs)}
    agree = t["both"] + t["neither"]
    p, lo, hi = wilson(agree, len(pairs))
    return {**t, "n": len(pairs), "agreement": {"k": agree, "n": len(pairs), "p": p, "ci95": [lo, hi]}}


def score(results, cases, site, coverage):
    by = {c["case_id"]: c for c in cases}
    rows = [(r, by[r["case_id"]]) for r in results if r.get("case_id") in by]
    obs = {r["case_id"]: observed(c, coverage) for r, c in rows}
    out = {"site": site, "n_visits": len(rows), "horizon_hours": HORIZON,
           "coverage_map": {"id": coverage["id"], "status": coverage["status"]}, "agent2": {}, "agent3": {}}
    for item in ("sepsis_lab_panel", "urinalysis", "chest_xray"):
        pairs = []
        for r, _ in rows:
            plan = ((r.get("agent2") or {}).get("result") or {}).get("workup_plan")
            if plan is None:
                continue
            rec = {e.get("item") for e in plan.get("recommendations") or []}
            pairs.append((item in rec, obs[r["case_id"]][item]))
        out["agent2"][item] = table(pairs)
    if site == "mimic":
        out["agent2"]["chest_xray"]["note"] = ("MIMIC report text often starts with the indication; chest radiographs "
                                               "are under-identified until radiology_detail exam names are used")
    asked = {f: [(r, first_asked(r, f)) for r, _ in rows] for f in
             ("antimicrobial_coverage", "fluid_type", "vasopressor_agent", "corticosteroids", "source_control",
              "repeat_lactate")}
    asked = {f: [(r, p) for r, p in v if p] for f, v in asked.items()}
    cov = asked["antimicrobial_coverage"]
    out["agent3"]["TX5_coverage"] = {
        "asked": len(cov),
        "mdr": table([(p.get("mdr_coverage"), obs[r["case_id"]]["mdr"]) for r, p in cov]),
        "anaerobes": table([(p.get("anaerobic_coverage"), obs[r["case_id"]]["anaerobes"]) for r, p in cov]),
        "antifungal_given_when_asked": sum(obs[r["case_id"]]["antifungal"] for r, _ in cov)}
    ft = asked["fluid_type"]
    known = [(p["decision"], obs[r["case_id"]]["fluid"]) for r, p in ft
             if p["decision"] in ("balanced_crystalloid", "saline") and obs[r["case_id"]]["fluid"] in ("balanced_crystalloid", "saline")]
    out["agent3"]["TX6_fluid_type"] = {"asked": len(ft), "comparable": len(known),
                                       "same_type": sum(a == b for a, b in known),
                                       "note": None if site == "mcmed" else "MIMIC records no fluid product"}
    out["agent3"]["TX7_vasopressin"] = {"asked": len(asked["vasopressor_agent"]), **table(
        [(p.get("add_vasopressin"), obs[r["case_id"]]["vasopressin"]) for r, p in asked["vasopressor_agent"]])}
    st = asked["corticosteroids"]
    out["agent3"]["TX8_corticosteroids"] = {"asked": len(st), **table(
        [(p.get("give_corticosteroids"), obs[r["case_id"]]["hydrocortisone"]) for r, p in st]),
        "other_steroid_given": sum(obs[r["case_id"]]["other_steroid"] for r, _ in st)}
    sc = asked["source_control"]
    out["agent3"]["TX9_source_control"] = {"asked": len(sc), "needed": sum(p["decision"] == "needed" for _, p in sc),
                                           "note": "no observed source-control record; clinician review"}
    out["agent3"]["TX10_repeat_lactate"] = {"asked": len(asked["repeat_lactate"]), **table(
        [(p.get("repeat_lactate"), obs[r["case_id"]]["repeat_lactate"]) for r, p in asked["repeat_lactate"]])}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--site", choices=CASES, required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--cases-suffix", default="_v6")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run = json.loads(pathlib.Path(a.run).read_text(encoding="utf-8"))
    cases = json.loads((paths.INPUT_DIR / CASES[a.site].format(s=a.cases_suffix)).read_text(encoding="utf-8"))["cases"]
    out = {"run": pathlib.Path(a.run).name, **score(run["results"], cases, a.site, load_coverage())}
    text = json.dumps(out, indent=1)
    if a.out:
        stem = pathlib.Path(a.out); stem.parent.mkdir(parents=True, exist_ok=True)
        stem.with_suffix(".json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
