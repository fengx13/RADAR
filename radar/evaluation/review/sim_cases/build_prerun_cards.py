#!/usr/bin/env python3
"""Step 3 of the review page: turn a RADAR run on the simulated review patients into compact card data.

Input: a run of pipeline.run_pipeline_vnext on cohortsim_review_sim4.json (simulated patients only; no patient
data) and the paths file written by export_review_cases.mjs. Output: review_prerun_cards.json, which the
review page embeds. Each case and order path gets RADAR's real output at T0 and at each checkpoint it
processed (until RADAR's first valid disposition, as in every RADAR run). Prints counts only.

    python evaluation/review/sim_cases/build_prerun_cards.py RUN.json [--out evaluation/review/sim_cases/review_prerun_cards.json]
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import pickle

HERE = pathlib.Path(__file__).resolve().parent
CUT = 240


def _t(s, n=CUT):
    s = " ".join(str(s or "").split())
    return s if len(s) <= n else s[: n - 1] + "…"


def _evidence(reply: dict) -> dict:
    sup = [_t(f"{e.get('patient_finding')}" + (f" [{e['statement_id']}]" if e.get("statement_id") else ""))
           for e in reply.get("supporting_evidence") or [] if isinstance(e, dict)]
    opp = [_t(f"{e.get('patient_finding')}" + (f" ({e['alternative_explanation']})" if e.get("alternative_explanation") else ""))
           for e in reply.get("opposing_evidence") or [] if isinstance(e, dict)]
    miss = [_t(m if isinstance(m, str) else (m.get("item") or m.get("field") or m.get("detail") or json.dumps(m)))
            for m in reply.get("missing_information") or []]
    return {"for": sup[:4], "against": opp[:4], "missing": miss[:4], "confidence_pct": reply.get("confidence_pct"),
            "leading_alternative": _t(reply.get("leading_alternative"), 160) or None}


def agent1(run: dict | None) -> dict | None:
    if not run:
        return None
    res = run.get("result") or {}
    nodes = []
    for step in run.get("trace") or []:
        reply = step.get("reply") or {}
        if not isinstance(reply, dict) or step.get("node") == "P_SEPSIS":
            continue
        nodes.append({"node": step.get("node"), "title": step.get("title"), "answer": step.get("answer"),
                      "decided_by": step.get("decided_by"), **_evidence(reply)})
    rf = res.get("risk_floor") or {}
    return {"tier": res.get("tier"), "shock_concern": res.get("shock_concern"), "terminal": run.get("terminal"),
            "risk_floor_applied": rf.get("applied"), "risk_score": rf.get("score"), "nodes": nodes}


def agent2(run: dict | None) -> dict | None:
    plan = ((run or {}).get("result") or {}).get("workup_plan")
    if not plan:
        return None
    return {"recommendations": [{"item": r.get("item"), "priority": r.get("priority"), "reason": _t(r.get("reason"))}
                                for r in plan.get("recommendations") or []],
            "already_addressed": [r.get("item") for r in plan.get("already_addressed") or []],
            "not_indicated": [{"item": r.get("item"), "reason": _t(r.get("reason"))} for r in plan.get("not_indicated") or []],
            "indeterminate": [{"item": r.get("item"), "missing": [_t(m if isinstance(m, str) else json.dumps(m), 120)
                                                                  for m in (r.get("missing_information") or [])[:3]]}
                              for r in plan.get("indeterminate") or []]}


def agent3(run: dict | None) -> dict | None:
    plan = ((run or {}).get("result") or {}).get("treatment_plan")
    if not plan:
        return None
    out = {}
    for key in ("antimicrobial_timing", "fluids", "vasopressors", "map_target", "antimicrobial_coverage", "repeat_lactate"):
        p = plan.get(key) or {}
        if p.get("decision") in (None, "not_asked"):
            continue
        out[key] = {"decision": p.get("decision"), "basis": [_t(b if isinstance(b, str) else (b.get("statement_id") or b.get("rule") or json.dumps(b)), 120)
                                                             for b in (p.get("basis") or [])[:3]]}
    for step in run.get("trace") or []:
        reply = step.get("reply") or {}
        node = step.get("node")
        if isinstance(reply, dict) and node:
            out.setdefault("nodes", []).append({"node": node, "title": step.get("title"), "answer": step.get("answer"),
                                                "decided_by": step.get("decided_by"), **_evidence(reply)})
    return out


def agent4(run: dict | None) -> dict | None:
    if not run:
        return None
    res = run.get("result") or {}
    loc = res.get("level_of_care") or {}
    det = lambda xs: [_t(x.get("detail") if isinstance(x, dict) else x) for x in (xs or [])[:4]]
    return {"status": res.get("status"), "disposition": res.get("disposition"), "category": loc.get("category"),
            "display": loc.get("display"), "decided_by": loc.get("decided_by"),
            "rule_reasons": [_t(x) for x in loc.get("rule_reasons") or []],
            "model_reasons": [_t(x) for x in loc.get("model_reasons") or []],
            "key_reasons": det(res.get("key_reasons")), "unresolved_risks": det(res.get("unresolved_risks")),
            "missing_information": det(res.get("missing_information")), "confidence": res.get("confidence"),
            "confidence_pct": res.get("confidence_pct"), "continue_workup": res.get("continue_workup")}


def build(run_path: pathlib.Path, paths_path: pathlib.Path, cases_path: pathlib.Path | None = None) -> dict:
    run = json.loads(run_path.read_text(encoding="utf-8"))
    paths = json.loads(paths_path.read_text(encoding="utf-8"))
    cases = {}
    if cases_path and cases_path.exists():
        data = json.loads(cases_path.read_text(encoding="utf-8"))
        cases = {c["case_id"]: c for c in (data["cases"] if isinstance(data, dict) else data)}
    cards = {r.get("case_id"): card(r, cases.get(r.get("case_id"))) for r in run.get("results") or [] if r.get("case_id") in paths}
    meta = run.get("meta") or {}
    return {"source": "RADAR pre-run on the simulated review patients", "model": meta.get("model"),
            "run_file": run_path.name, "generated_from": meta.get("git_commit") or meta.get("code_version"),
            "paths": paths, "cards": cards}


_MODELS = {}


def _model(env):
    path = os.environ.get(env)
    if not path:
        return None
    if path not in _MODELS:
        _MODELS[path] = pickle.loads(pathlib.Path(path).read_bytes())
    return _MODELS[path]


def add_fitted(cd: dict, r: dict, case: dict | None) -> dict:
    """PY-230 (Yana, 2026-12-03): the RADAR sepsis score (RADAR_SCORE_MODEL, riskmodel.radar_score) on every
    assessment and the fitted confidence (RADAR_CONFIDENCE_MODEL, riskmodel.confidence) on tests, antimicrobial
    timing and level of care. When the confidence model is set, the language model's self-reported percentages are
    no longer shown (decided 2026-10-26: self-reported confidence is kept in the log only)."""
    score_model, conf = _model("RADAR_SCORE_MODEL"), _model("RADAR_CONFIDENCE_MODEL")
    if score_model is not None:
        from radar.riskmodel.radar_score import score
        pairs = [(0.0, r.get("agent1_t0"), cd["t0"])] + [
            (float(c.get("cutoff_time") or 0.0), c.get("agent1_reassessment"), x)
            for c, x in zip([c for c in r.get("checkpoints") or [] if str(c.get("checkpoint_status", "")).startswith("processed")], cd["checkpoints"])]
        for t, a1run, slot in pairs:
            if slot.get("agent1") is not None:
                s = score(score_model, a1run, t)
                slot["agent1"]["radar_score"] = None if s is None else round(s, 4)
    if conf is None or case is None:
        return cd
    from radar.riskmodel import confidence as cf
    for slot in [cd["t0"]] + cd["checkpoints"]:
        for n in ((slot.get("agent1") or {}).get("nodes") or []) + ((slot.get("agent3") or {}).get("nodes") or []):
            n["confidence_pct"] = None
        if slot.get("agent4"):
            slot["agent4"]["confidence_pct"] = None
            slot["agent4"]["confidence"] = None
    by_cp = {"T0": cd["t0"], **{x["id"]: x for x in cd["checkpoints"]}}
    cond = {}   # PY-231: checkpoint -> {R1..R4: P(condition)}
    items = {s.get("node"): s.get("item") for s in (r.get("agent2") or {}).get("trace") or [] if isinstance(s, dict)}
    for fam, f, _label, desc in cf.rows_for(r, case, cf.load_coverage(), conf.get("abx_window", 6)):
        if fam not in conf["models"]:
            continue
        X, _ = cf.to_matrix([(fam, f, None, desc)], conf["columns"][fam])
        pct = round(100 * float(conf["models"][fam].predict_proba(X)[0, 1]), 1)
        slot = by_cp.get(desc.get("checkpoint"))
        if slot is None:
            continue
        if fam == "A2" and slot.get("agent2"):
            item = items.get(desc.get("node"))
            for k in ("recommendations", "not_indicated", "indeterminate"):
                for rec in slot["agent2"].get(k) or []:
                    if rec.get("item") == item:
                        rec["confidence_pct"] = pct
        elif fam == "A3" and slot.get("agent3"):
            for n in slot["agent3"].get("nodes") or []:
                if n.get("node") == "TX1":
                    n["confidence_pct"] = pct
        elif fam == "A4" and slot.get("agent4"):
            slot["agent4"]["confidence_pct"] = pct
        elif fam in ("R1", "R2", "R3", "R4"):
            # PY-231: Agent 1 nodes; pct is P(condition), shown as confidence in a definite answer or as likelihood
            p_cond = pct / 100
            cond.setdefault(desc["checkpoint"], {})[fam] = p_cond
            kind, val = cf.displayed(p_cond, desc.get("answer"))
            for n in (slot.get("agent1") or {}).get("nodes") or []:
                if n.get("node") == desc.get("node"):
                    n["confidence_pct"] = val if kind == "confidence" else None
                    n["likelihood_pct"] = val if kind == "likelihood" else None
    # PY-231: items without a reference in the record take the number of the judgement that triggers them
    a2_answers = {s.get("node"): s.get("answer") for s in (r.get("agent2") or {}).get("trace") or [] if isinstance(s, dict)}
    carry = {}
    for slot_id, slot in by_cp.items():          # T0 first, then checkpoints in order
        carry = {**carry, **(cond.get(slot_id) or {})}
        pc = carry
        if slot.get("agent1") is not None and "R4" in pc:
            # PY-231: the shock badge has a number even when RADAR did not ask about shock at this point
            slot["agent1"]["shock_pct"] = round(100 * pc["R4"], 1)
        if slot_id == "T0" and slot.get("agent2"):
            for node, item in items.items():
                spec = cf.CONDITION_OF.get(node)
                if not spec or spec[0] not in pc:
                    continue
                act = a2_answers.get(node) in spec[1]
                val = round(100 * (pc[spec[0]] if act else 1 - pc[spec[0]]), 1)
                for k in ("recommendations", "not_indicated", "indeterminate"):
                    for rec in slot["agent2"].get(k) or []:
                        if rec.get("item") == item and rec.get("confidence_pct") is None:
                            rec["confidence_pct"] = val
        for n in (slot.get("agent3") or {}).get("nodes") or []:
            spec = cf.CONDITION_OF.get(n.get("node"))
            if not spec or spec[0] not in pc:
                continue
            if n.get("answer") == "indeterminate":
                n["likelihood_pct"] = round(100 * pc[spec[0]], 1)
            else:
                act = n.get("answer") in spec[1]
                n["confidence_pct"] = round(100 * (pc[spec[0]] if act else 1 - pc[spec[0]]), 1)
    cd["fitted"] = {"radar_score": score_model is not None, "confidence": True}
    return cd


def card(r: dict, case: dict | None = None) -> dict:
    """Card data for one pipeline result (also used by the live server)."""
    cps = []
    for c in r.get("checkpoints") or []:
        if not str(c.get("checkpoint_status", "")).startswith("processed"):   # PY-230: also after the disposition
            continue
        cps.append({"id": c.get("checkpoint_id"), "cutoff": c.get("cutoff_time"),
                    "new_results": [n.get("item") for n in c.get("newly_available_results") or []],
                    "agent1": agent1(c.get("agent1_reassessment")), "agent3": agent3(c.get("agent3")),
                    "agent4": agent4(c.get("agent4"))})
    cd = {"status": r.get("status"), "stopped_at": r.get("stopped_at"), "stop_reason": _t(r.get("stop_reason"), 200),
          "final_disposition": r.get("final_simulated_disposition"),
          "t0": {"agent1": agent1(r.get("agent1_t0")), "agent2": agent2(r.get("agent2")), "agent4": agent4(r.get("agent4_t0"))},
          "checkpoints": cps}
    return add_fitted(cd, r, case)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--paths", default=str(HERE / "cohortsim_review_sim4_paths.json"))
    ap.add_argument("--out", default=str(HERE / "review_prerun_cards.json"))
    ap.add_argument("--cases", default=str(HERE / "cohortsim_review_sim4.json"),
                    help="the simulated cases the run used (needed for the fitted confidence)")
    a = ap.parse_args(argv)
    data = build(pathlib.Path(a.run), pathlib.Path(a.paths), pathlib.Path(a.cases))
    pathlib.Path(a.out).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    st = {}
    for c in data["cards"].values():
        st[c["status"]] = st.get(c["status"], 0) + 1
    print(f"cards: {len(data['cards'])} of {len(data['paths'])} paths; statuses {st} -> {a.out}")


if __name__ == "__main__":
    main()
