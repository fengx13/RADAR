#!/usr/bin/env python3
"""Classify every abstention ("needs clinician judgement") in a pipeline run (metric 8 / to-do #4).

Categories (stable codes for the paper):
  U1 missing_input      a required upstream field was absent (abstain_reason upstream_missing; D0 structural stop)
  U2 output_contract    the model reply failed validation after the retry (invalid_model_output);
                        subtype = the failure family of the last attempt (field reference, citation, schema,
                        confidence, answer not allowed)
  U3 no_safe_disposition the graph ruled out ward/observation and discharge was not supported
                        (discharge_not_supported_without_alternative_disposition); subtype = what the model
                        said was missing, by keyword family (pending microbiology, repeat lactate, oxygen or
                        respiratory status, arterial gas, alternative-diagnosis testing, treatment response, other)
  U4 accepted_insufficiency the model answered insufficient_evidence/indeterminate and it was accepted
                        (includes clinician_review_concern: D4 concern outside the blockable list, PY-174)
  U5 routing_or_runner  routing error, budget or transport stop, runner error
Only codes and counts are printed; model free text is matched internally and never printed.

Abstention record (to-do #5): with --records-out, one JSON line per abstention is written (case id,
agent, time point, last node, code, subtypes, blocking field paths, the model's stated missing
information, and whether a later checkpoint of the same agent reached a usable answer). Records
are patient-level and must stay under RADAR_output (the option refuses any other folder).
The summary adds the recoverable share: abstentions followed by a usable later answer.

    python -m evaluation.abstention_taxonomy --run RADAR_output/<run>/<file>.json [--out results/current/abstention_<tag>]
        [--records-out RADAR_output/<run>/abstention_records.jsonl]
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import re

from radar.common import paths

FAMILIES = [("pending_microbiology", r"culture|microbio|gram stain"),
            ("repeat_lactate", r"lactate"),
            ("oxygen_or_respiratory", r"oxygen|o2|spo2|respiratory status|work of breathing|supplemental"),
            ("arterial_gas", r"arterial|pao2|blood gas|abg"),
            ("alternative_diagnosis_testing", r"alternative|troponin|ecg|chest imaging|ct |x-ray|imaging"),
            ("treatment_response", r"respon|antimicrobial|administered|fluid"),
            ("ongoing_treatment_field", r"ongoing_treatment")]


def family(texts):
    joined = " ".join(str(t) for t in texts).lower()
    hits = [name for name, pat in FAMILIES if re.search(pat, joined)]
    return hits or ["other"]


def failure_family(codes):
    joined = " ".join(codes)
    for name, pat in (("field_reference", r"field"), ("citation", r"cit|quote|statement|scope"),
                      ("confidence", r"confidence"), ("answer_not_allowed", r"answer_not_allowed|V1_"),
                      ("schema", r"schema|missing_field|unparseable|not_an_object")):
        if re.search(pat, joined, re.I):
            return name
    return "other"


def classify(run):
    """Return (code, subtypes) for an abstained agent run, else None."""
    res = (run or {}).get("result") or {}
    abstained = res.get("status") == "abstain" or res.get("tier") == "abstained" or run.get("terminal") == "T_ABSTAIN"
    if not abstained:
        return None
    reason = res.get("abstain_reason") or ""
    missing = res.get("missing_information") or []
    if reason == "upstream_missing" or any(s.get("node") == "D0_T0" and s.get("outcome") == "abstained" for s in run.get("trace") or []):
        return "U1_missing_input", family(missing)
    if reason == "invalid_model_output":
        last = [s for s in run.get("trace") or [] if s.get("attempts")]
        codes = (last[-1]["attempts"][-1].get("failures") or []) if last else list(missing)
        return "U2_output_contract", [failure_family(codes)]
    if reason.startswith("discharge_not_supported"):
        return "U3_no_safe_disposition", family(missing)
    if reason in ("insufficient_evidence", "indeterminate", "clinician_review_concern") or res.get("status") == "insufficient_evidence":
        return "U4_accepted_insufficiency", family(missing)
    return "U5_routing_or_runner", [reason or "unspecified"]


FIELD = re.compile(r"^[a-z0-9_]+(\.[a-z0-9_]+)+$")


def usable(run):
    res = (run or {}).get("result") or {}
    return bool(run) and not classify(run) and (res.get("status") in ("decision", "continue_workup", "complete")
                                                  or res.get("tier") not in (None, "abstained") or run.get("status") == "complete")


def abstention_records(r):
    """One dict per abstention in case r, in pathway order."""
    seq = list(agent_runs_with_id(r))
    out = []
    for i, (agent, when, cid, cutoff, run) in enumerate(seq):
        got = classify(run) if run else None
        if not got:
            continue
        res = run.get("result") or {}
        missing = [str(m) for m in res.get("missing_information") or []]
        later = [x for x in seq[i + 1:] if x[0] == agent and x[4]]
        out.append({"case_id": r.get("case_id"), "agent": agent, "time": when, "checkpoint": cid, "cutoff_h": cutoff,
                    "last_node": next((s.get("node") for s in reversed(run.get("trace") or []) if s.get("node")), None),
                    "code": got[0], "subtypes": got[1],
                    "blocking_fields": [m.split(":")[-1] for m in missing if FIELD.match(m.split(":")[-1])],
                    "stated_missing": missing,
                    "later_checkpoints": len(later),
                    "recovered_later": any(usable(x[4]) for x in later),
                    "final_disposition": r.get("final_simulated_disposition")})
    return out


def agent_runs_with_id(r):
    yield "A1", "T0", "T0", 0.0, r.get("agent1_t0")
    yield "A2", "T0", "T0", 0.0, r.get("agent2")
    yield "A4", "T0", "T0", 0.0, r.get("agent4_t0")
    for c in r.get("checkpoints") or []:
        if not str(c.get("checkpoint_status", "")).startswith("processed"):
            continue
        for agent, key in (("A1", "agent1_reassessment"), ("A3", "agent3"), ("A4", "agent4")):
            yield agent, "checkpoint", c.get("checkpoint_id"), c.get("cutoff_time"), c.get(key)


def agent_runs(r):
    yield "A1", "T0", r.get("agent1_t0")
    yield "A2", "T0", r.get("agent2")
    yield "A4", "T0", r.get("agent4_t0")
    for c in r.get("checkpoints") or []:
        if not str(c.get("checkpoint_status", "")).startswith("processed"):
            continue
        yield "A1", "checkpoint", c.get("agent1_reassessment")
        yield "A3", "checkpoint", c.get("agent3")
        yield "A4", "checkpoint", c.get("agent4")


def taxonomy(results):
    by_code, by_sub, by_agent = collections.Counter(), collections.Counter(), collections.Counter()
    cases_with = set()
    runner = collections.Counter(r.get("status") for r in results if r.get("status") in ("runner_error", "budget_stop"))
    for r in results:
        for agent, when, run in agent_runs(r):
            got = classify(run) if run else None
            if not got:
                continue
            code, subs = got
            cases_with.add(r.get("case_id"))
            by_code[code] += 1
            by_agent[f"{agent}@{when}:{code}"] += 1
            for s in subs:
                by_sub[f"{code}:{s}"] += 1
    if runner:
        by_code["U5_routing_or_runner"] += sum(runner.values())
        for k, v in runner.items():
            by_sub[f"U5_routing_or_runner:{k}"] += v
    recs = [x for r in results for x in abstention_records(r)]
    eligible = [x for x in recs if x["later_checkpoints"]]
    return {"n_cases": len(results), "cases_with_any_abstention": len(cases_with),
            "recoverable": {"abstentions": len(recs), "with_later_checkpoint": len(eligible),
                            "recovered_later": sum(x["recovered_later"] for x in eligible)},
            "abstentions_by_code": dict(by_code), "by_agent_and_time": dict(by_agent),
            "subtypes": dict(by_sub)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, nargs="+")
    ap.add_argument("--out", default=None)
    ap.add_argument("--records-out", default=None, help="patient-level JSONL; must be inside RADAR_output")
    a = ap.parse_args()
    if a.records_out:
        target = pathlib.Path(a.records_out).resolve()
        if paths.OUTPUT_DIR.resolve() not in target.parents:
            ap.error("--records-out must be inside RADAR_output (patient-level records)")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as fh:
            for p in a.run:
                for r in json.loads(pathlib.Path(p).read_text(encoding="utf-8"))["results"]:
                    for x in abstention_records(r):
                        fh.write(json.dumps({"run": pathlib.Path(p).name, **x}, ensure_ascii=False) + "\n")
    out = {pathlib.Path(p).name: taxonomy(json.loads(pathlib.Path(p).read_text(encoding="utf-8"))["results"]) for p in a.run}
    text = json.dumps(out, indent=1)
    if a.out:
        stem = pathlib.Path(a.out); stem.parent.mkdir(parents=True, exist_ok=True)
        stem.with_suffix(".json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
