#!/usr/bin/env python3
"""
Agent 2 (diagnostic workup) — sequential accumulation graph.

Workflow:
    W1 blood cultures
    -> W2 lactate
    -> W3 source-directed workup
    -> W4 alternative-diagnosis workup
    -> WORKUP_COMPLETE

Engineering pattern follows Agent 1:
  1. control flow       : code + decision graph
  2. evidence supply    : node-scoped verbatim guideline injection
  3. clinical judgement : model selects one closed-set answer per node
  4. validation         : V1 / V2 / V3
  5. one repair retry   : then abstain
  6. final output       : accumulated workup decisions

Usage:
    python agents/run_agent2.py --infile agent2_synthetic_cases.json --dry-run

Real model:
    python agents/run_agent2.py \
        --infile agent2_cases.json \
        --model claude-sonnet-5-5
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
import time

from radar.common import output_brevity
from radar.common.prompt_view import prompt_view
from radar.common import parallel
from radar.common import model_usage

from radar.common.integration_schema import strip_inference_forbidden
from radar.common import paths
from radar.common.guideline_library import extra_statements
from radar.common.confidence import check_and_label
from radar.common import minimum_evidence


# ---------------------------------------------------------------------
# paths / static resources
# ---------------------------------------------------------------------

HERE = pathlib.Path(__file__).resolve().parent
ROOT = paths.ROOT
GRAPH_PATH = paths.GRAPH / "agent2_decision_graph.json"
STATEMENTS_PATH = paths.PARSED / "ssc2026_statements.json"

GRAPH = json.loads(GRAPH_PATH.read_text(encoding="utf-8"))

STMTS = {
    s["id"]: s
    for s in json.loads(
        STATEMENTS_PATH.read_text(encoding="utf-8")
    )
}
# Non-SSC guidelines (KDIGO 2012 AKI, ...), see common/guideline_library.py.
STMTS.update(extra_statements())


# ---------------------------------------------------------------------
# prompt
# ---------------------------------------------------------------------

SYSTEM = """
You are one node of a guideline-grounded diagnostic workup system
for suspected sepsis in the emergency department.

Your output is a workup recommendation. It is not evidence that a test was
ordered, collected, resulted, or available at any particular time.

You are shown:

(a) the patient information available at T0,
(b) the current investigation status available at T0, and
(c) the complete verbatim guideline statements available to THIS node.

You must answer ONLY the current node question.

The Agent 2 workflow evaluates four workup categories independently:
1. blood cultures
2. serum lactate
3. source-directed imaging or sampling
4. evaluation of important noninfectious alternative diagnoses

Rules:

- `answer` must be exactly one of the allowed values.
- Do not recommend workup outside the category being evaluated by this node.
- Use only information that was available at T0.
- Do not use laboratory, microbiology, imaging, or other investigation results
  that became available after T0.
- Do not infer that a test was not performed simply because no record is present.
- Use `already_addressed` only when the supplied T0 data document that the
  investigation was already ordered, collected, or otherwise addressed.
- Use `not_indicated` only when the available clinical information supports
  that additional workup in this category is not indicated.
- When the available information is insufficient to make the decision,
  return `indeterminate`.
- Do not invent a specific imaging modality or source-specific diagnostic test
  unless directly supported by an approved source supplied to this node.
- A guideline recommendation to order a test is not evidence about the result
  of that test.

Citation rules:

- Every cited statement id must appear in this node's supplied guideline scope.
- Every `quote` must be copied verbatim from the supplied guideline text.
- If a patient-specific reasoning point has no directly supporting supplied
  guideline statement, use statement_id=null and quote=null.
- Never invent a citation.

Return ONE JSON object and nothing else:

{
  "answer": "<one of the allowed values>",
  "supporting_evidence": [
    {
      "patient_finding": "...",
      "statement_id": "stmt_00X",
      "quote": "...",
      "implication": "..."
    }
  ],
  "opposing_evidence": [
    {
      "patient_finding": "...",
      "statement_id": null,
      "quote": null,
      "implication": "..."
    }
  ],
  "missing_information": ["..."],
  "confidence_pct": <integer 0-100: your probability that an expert clinician reviewing the same information would judge this answer correct>
}
""".strip()
SYSTEM += output_brevity.RULE  # PY-181


# ---------------------------------------------------------------------
# material injection
# ---------------------------------------------------------------------

def materials(node: dict) -> str:
    """Materialize the frozen statement scope for one Agent 2 node."""
    blocks = []

    for sid in node["scope"]:
        if sid not in STMTS:
            raise KeyError(
                f"{sid} is in node scope but missing from statement library"
            )

        s = STMTS[sid]

        head = f"[{sid}] ({s.get('strength')}"

        if s.get("certainty"):
            head += f", {s['certainty']} certainty"

        if s.get("source"):
            head += f" — {s['source']}"

        head += ")"

        block = [
            head,
            s["statement"],
        ]

        for remark in s.get("remarks") or []:
            block.append(f"Remark: {remark}")

        blocks.append("\n".join(block))

    return "\n\n".join(blocks)


def patient_input(case: dict) -> dict:
    """
    Return inference-safe T0 input.

    Evaluation-only fields should live outside case['input'].
    """
    return strip_inference_forbidden(case.get("input", {}))


def upstream_recognition_context(case: dict) -> dict:
    """Whitelist Agent 1 outputs; ESRP and other upstream internals stay excluded."""
    source = strip_inference_forbidden(case.get("agent1_context") or {})
    context = {
        "tier": source.get("tier"),
        "shock_concern": source.get("shock_concern"),
        "decision_time": source.get("decision_time", "T0"),
        "provenance": source.get("provenance", "unavailable"),
    }
    if "leading_alternative" in source:   # only when the run passes it (PY-162)
        context["leading_alternative"] = source["leading_alternative"]
    return context


def user_prompt(node: dict, case: dict, materials_text: str) -> str:
    return (
        "GUIDELINE STATEMENTS AVAILABLE AT THIS NODE\n"
        + "=" * 60
        + "\n"
        + materials_text
        + "\n\n"
        + "PATIENT AT T0\n"
        + "=" * 60
        + "\n"
        + json.dumps(
            prompt_view(patient_input(case)),  # PY-186: no bookkeeping metadata
            ensure_ascii=False,
            separators=(",", ":"),  # PY-185: compact
        )
        + "\n\n"
        + "UPSTREAM AGENT 1 RECOGNITION CONTEXT\n"
        + "=" * 60
        + "\n"
        + (
            "The upstream recognition tier is contextual information. Use it together "
            "with the current T0 patient state and node-specific guideline scope when "
            "deciding whether this workup item is recommended, already addressed, not "
            "indicated, or indeterminate. It does not override direct patient evidence "
            "or guideline scope.\n"
        )
        + json.dumps(upstream_recognition_context(case), ensure_ascii=False)
        + "\n\n"
        + "WORKUP CATEGORY\n"
        + "=" * 60
        + "\n"
        + node["item"]
        + "\n\n"
        + "QUESTION\n"
        + "=" * 60
        + "\n"
        + node["question"]
        + "\n"
        + f"allowed answers: {node['allowed_answers']}"
    )


# ---------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------

def normalise(text: str) -> str:
    """
    Verbatim matching tolerant only to quote style and whitespace.
    Same philosophy as Agent 1 V3.
    """
    text = (text or "")
    text = (
        text.replace("“", '"')
        .replace("”", '"')
        .replace("’", "'")
    )

    return re.sub(r"\s+", " ", text).strip().lower()


def normalize_statement_ids(candidate, node):
    """PY-215 (Yana, 2026-11-11): the model sometimes writes "stmt_" in front of a non-SSC statement id
    (e.g. "stmt_nice_ng253_1_11_2"). When the id without that prefix is in this node's scope, use it and keep
    what was written in statement_id_as_written. Any other id is left for V2 to reject."""
    if not isinstance(candidate, dict):
        return candidate
    scope = set(node.get("scope") or [])
    for field in ("supporting_evidence", "opposing_evidence"):
        for ev in candidate.get(field) or []:
            sid = ev.get("statement_id") if isinstance(ev, dict) else None
            if isinstance(sid, str) and sid not in scope and sid.startswith("stmt_") and sid[5:] in scope:
                ev["statement_id_as_written"] = sid
                ev["statement_id"] = sid[5:]
    return candidate


def validate(reply: dict, node: dict, materials_text: str):
    """
    V1: answer must be allowed.
    V2: citation id must be inside current node scope.
    V3: quote must appear verbatim in injected materials.
    """

    failures = []

    stats = {
        "cited": 0,
        "uncited": 0,
    }

    if not isinstance(reply, dict):
        return False, ["not_an_object"], stats

    # V1
    answer = reply.get("answer")

    if answer not in node["allowed_answers"]:
        failures.append(
            f"V1_answer_not_allowed:{answer!r}"
        )

    # Basic schema checks
    for field in (
        "supporting_evidence",
        "opposing_evidence",
        "missing_information",
    ):
        if field not in reply:
            failures.append(
                f"schema_missing_field:{field}"
            )

    failures += check_and_label(reply)

    scope = set(node["scope"])
    # haystack = normalise(materials_text)

    # V2 / V3
    for field in (
        "supporting_evidence",
        "opposing_evidence",
    ):

        evidence = reply.get(field) or []

        if not isinstance(evidence, list):
            failures.append(
                f"schema_not_list:{field}"
            )
            continue

        for ev in evidence:

            if not isinstance(ev, dict):
                failures.append(
                    f"schema_invalid_evidence:{field}"
                )
                continue

            sid = ev.get("statement_id")
            quote = ev.get("quote")

            # explicitly uncited evidence is permitted
            if sid is None and quote is None:
                stats["uncited"] += 1
                continue

            stats["cited"] += 1

            # citation/quote must appear together
            if sid is None or quote is None:
                failures.append(
                    f"V2V3_incomplete_citation:{field}:{sid}"
                )
                continue

            # V2
            if sid not in scope:
                failures.append(
                    f"V2_out_of_scope:{field}:{sid}"
                )

            # V3
            # V3
            if sid in STMTS:
                specific_text = STMTS[sid]["statement"]

                for remark in STMTS[sid].get("remarks") or []:
                    specific_text += "\n" + remark

                if normalise(quote) not in normalise(specific_text):
                    failures.append(
                        f"V3_quote_not_verbatim:{field}:{sid}"
                    )

    return not failures, failures, stats


# ---------------------------------------------------------------------
# model call
# ---------------------------------------------------------------------

CAPS = {
    "temperature": True,
    "seed": True,
}

FINGERPRINTS = set()
MODEL_SNAPSHOTS = set()


def call_model(
    client,
    model,
    system,
    user,
    temperature,
    seed,
):
    kwargs = {
        "model": model,
        "response_format": {
            "type": "json_object"
        },
        "messages": [
            {
                "role": "system",
                "content": system,
            },
            {
                "role": "user",
                "content": user,
            },
        ],
    }

    if temperature is not None and CAPS["temperature"]:
        kwargs["temperature"] = temperature

    if seed is not None and CAPS["seed"]:
        kwargs["seed"] = seed

    kwargs.update(model_usage.request_options())

    while True:
        try:
            response = client.chat.completions.create(
                **kwargs
            )
            break

        except Exception as exc:

            msg = str(exc)

            dropped = model_usage.drop_rejected(kwargs, exc)

            if dropped is None:
                raise

            if dropped in CAPS:
                CAPS[dropped] = False

            print(
                f"[note] {model} does not accept "
                f"{dropped}; continuing without it."
            )

    model_usage.record(sys.modules[__name__], response)
    fingerprint = getattr(
        response,
        "system_fingerprint",
        None,
    )

    if fingerprint:
        FINGERPRINTS.add(fingerprint)

    returned_model = getattr(response, "model", None)
    if returned_model:
        MODEL_SNAPSHOTS.add(returned_model)

    tokens = (
        response.usage.total_tokens
        if response.usage
        else None
    )

    return (
        response.choices[0].message.content,
        tokens,
    )


def parse_json(text):
    try:
        return json.loads(text)

    except Exception:
        match = re.search(
            r"\{.*\}",
            text or "",
            re.S,
        )

        if match:
            try:
                return json.loads(
                    match.group(0)
                )
            except Exception:
                pass

    return None


# ---------------------------------------------------------------------
# dry-run stub
# ---------------------------------------------------------------------

def get_investigation_status(case: dict, item: str):
    """
    Optional structured field for future Agent 2 cases:

    input.investigation_status = {
        "blood_cultures": "...",
        "serum_lactate": "...",
        "source_imaging_or_sampling": "...",
        "alternative_diagnosis_testing": "..."
    }
    """

    status = (
        case.get("input", {})
        .get("investigation_status", {})
        .get(item)
    )

    return status


def stub(node: dict, case: dict):
    """
    Offline stand-in.

    It does NOT attempt clinical reasoning.
    It only exercises graph traversal, accumulation,
    validation, and output construction.
    """

    status = get_investigation_status(
        case,
        node["item"],
    )

    if status in {
        "ordered",
        "collected",
        "performed",
        "pending",
        "result_available_before_T0",
        "already_addressed",
    }:
        answer = "already_addressed"

    elif status in {
        "not_indicated",
    }:
        answer = "not_indicated"

    elif status == "not_ordered":
        answer = "recommend"
#
    elif status == "no_record_before_T0":
        answer = "indeterminate"
    else:
        answer = "indeterminate"

    # Guideline citation is useful when the dry-run answer is "recommend".
    # For status-based answers such as already_addressed/not_indicated,
    # the status itself comes from the patient input rather than the guideline.

    if answer == "recommend":
        sid = node["scope"][0]

        supporting_evidence = [
            {
                "patient_finding": (
                    f"dry-run investigation status: {status!r}"
                ),
                "statement_id": sid,
                "quote": STMTS[sid]["statement"],
                "implication": (
                    "The investigation has not yet been addressed, "
                    "and the supplied guideline supports evaluating "
                    "this workup category."
                ),
            }
        ]

    else:
        supporting_evidence = [
            {
                "patient_finding": (
                    f"dry-run investigation status: {status!r}"
                ),
                "statement_id": None,
                "quote": None,
                "implication": (
                    "This dry-run decision is based on the structured "
                    "T0 investigation status."
                ),
            }
        ]

    response = {
        "answer": answer,
        "supporting_evidence": supporting_evidence,
        "opposing_evidence": [],
        "missing_information": (
            [
                f"Whether {node['item']} was addressed before or at T0"
            ]
            if answer == "indeterminate"
            else []
        ),
        "confidence_pct": 50,
    }

    return json.dumps(
        response,
        ensure_ascii=False,
    )


# ---------------------------------------------------------------------
# accumulation
# ---------------------------------------------------------------------

def empty_plan():
    return {
        "recommendations": [],
        "already_addressed": [],
        "not_indicated": [],
        "indeterminate": [],
    }


def accumulate(
    plan: dict,
    node_id: str,
    node: dict,
    reply: dict,
):
    """
    Turn one valid node answer into one final-plan entry.
    """

    answer = reply["answer"]
    mapping = node["decision_mapping"][answer]

    item = node["item"]

    cited_basis = []

    for field in (
        "supporting_evidence",
        "opposing_evidence",
    ):
        for ev in reply.get(field) or []:
            sid = ev.get("statement_id")

            if (
                sid is not None
                and sid not in cited_basis
            ):
                cited_basis.append(sid)

    if answer == "recommend":

        plan["recommendations"].append(
            {
                "item": item,
                "priority": mapping["priority"],
                "node": node_id,
                "basis": cited_basis,
                "reason": (
                    reply.get(
                        "supporting_evidence"
                    )
                    or [{}]
                )[0].get(
                    "implication",
                    "",
                ),
            }
        )

    elif answer == "already_addressed":

        plan["already_addressed"].append(
            {
                "item": item,
                "node": node_id,
                "status": "already_addressed",
            }
        )

    elif answer == "not_indicated":

        plan["not_indicated"].append(
            {
                "item": item,
                "node": node_id,
            }
        )

    elif answer == "indeterminate":

        plan["indeterminate"].append(
            {
                "item": item,
                "node": node_id,
                "missing_information":
                    reply.get(
                        "missing_information",
                        [],
                    ),
            }
        )


# ---------------------------------------------------------------------
# graph walk
# ---------------------------------------------------------------------

def w1_code_decision(node_id: str, case: dict):
    """PY-175 (ISSUES A2-1): Agent 1 tier unlikely but R1 (evidence to suspect infection) indeterminate ->
    W1 blood cultures is indeterminate (left to the clinician), not "not indicated". No model call."""
    if node_id != "W1":
        return None
    ctx = case.get("agent1_context") or {}
    if ctx.get("tier") != "unlikely_sepsis" or case.get("agent1_infection_evidence") != "indeterminate":
        return None
    return {"answer": "indeterminate", "supporting_evidence": [], "opposing_evidence": [],
            "missing_information": ["Agent 1 could not decide whether infection is suspected (R1 indeterminate); "
                                    "the clinician decides on blood cultures."],
            "confidence_pct": None, "decided_by": "code_unlikely_tier_r1_indeterminate"}


# PY-210 (Yana, 2026-11-10, after clinician review by Dave): W6 12-lead ECG, decided in code.
# The sepsis guidelines (SSC 2026, NICE NG253) make no ECG recommendation. Triggers: the scoped ACS 2025 /
# HF 2022 / stroke 2026 recommendations, the clinician panel rule (age >= 65 with triage hypotension) and
# observed ED practice (graph node W6 practice_rule). No trigger -> not_indicated (left to the clinician).
ECG_TRIGGERS = (
    ("acs2025::3_1_2_1", "acute coronary syndrome (chest pain or pressure)",
     re.compile(r"chest\s*(pain|pressure|tight|discomfort)|angina|\bcp\b", re.I)),
    ("stroke2026::3_3_1", "stroke (stroke-like symptoms)",
     re.compile(r"stroke|\bcva\b|\btia\b|slurred|facial droop|aphasia|hemipar|hemipleg", re.I)),
    ("hf2022::4_1_1_3", "heart failure (named in the complaint)",
     re.compile(r"heart failure|\bchf\b", re.I)),
)
ECG_DYSPNEA = re.compile(r"dyspn|short(ness)?\s*of\s*breath|\bsob\b|difficulty breathing", re.I)
ECG_HF_HISTORY = re.compile(r"heart failure|\bchf\b|hfref|hfpef|cardiomyopathy", re.I)
ECG_PRACTICE_COMPLAINTS = (
    ("syncope, presyncope or dizziness",
     re.compile(r"syncop|faint|passed out|presyncop|near.?syncop|dizz|lighthead|\bloc\b", re.I)),
    ("palpitations", re.compile(r"palpitat|irregular heart|racing heart|heart racing", re.I)),
    ("shortness of breath", ECG_DYSPNEA),
)
ECG_WEAK = re.compile(r"weak|fatigue|malaise|altered|confus|letharg|ams\b|mental status|unrespons", re.I)
ECG_ARRHYTHMIA = re.compile(r"atrial fib|afib|a-fib|flutter|arrhythm|pacemaker|\bicd\b|heart block|svt|"
                            r"ventricular tachy", re.I)
ECG_DONE = {"ordered", "collected", "completed", "resulted", "done", "already_addressed"}
ECG_CLINICIAN_SOURCE = "clinician panel rule (Dave, 2026-11-10)"
ECG_PRACTICE_SOURCE = "observed ED practice (graph node W6 practice_rule)"


def _ecg_evidence(sid, implication):
    return {"statement_id": sid, "quote": STMTS[sid]["statement"], "implication": implication}


def _ecg_rule(source, implication):
    return {"statement_id": None, "quote": None, "source": source, "implication": implication}


def w6_ecg_code_decision(node_id: str, case: dict):
    """PY-210: W6 12-lead ECG answered in code from T0 information. Returns None for other nodes."""
    if node_id != "W6":
        return None
    reply = {"supporting_evidence": [], "opposing_evidence": [], "missing_information": [],
             "confidence_pct": None}
    status = get_investigation_status(case, "ecg_12_lead")
    if isinstance(status, str) and status.strip().lower() in ECG_DONE:
        return dict(reply, answer="already_addressed", decided_by="code_ecg_already_addressed")
    t0 = patient_input(case)
    complaint = str(t0.get("chief_complaint") or "")
    history = " ".join(str(x) for x in t0.get("comorbidities") or []) + " " + json.dumps(
        (t0.get("prior_history") or {}).get("problem_list") or [], ensure_ascii=False)
    support = [_ecg_evidence(sid, f"Chief complaint suggests {label}: ECG now.")
               for sid, label, pattern in ECG_TRIGGERS if pattern.search(complaint)]
    if (not any(e["statement_id"] == "hf2022::4_1_1_3" for e in support)
            and ECG_DYSPNEA.search(complaint) and ECG_HF_HISTORY.search(history)):
        support.append(_ecg_evidence("hf2022::4_1_1_3",
                                     "Shortness of breath with known heart failure (possible heart failure "
                                     "presentation): ECG now."))
    age = t0.get("age")
    vitals = t0.get("triage_vitals") or {}
    sbp, dbp, hr = vitals.get("sbp"), vitals.get("dbp"), vitals.get("heart_rate")
    map_now = vitals.get("map")
    if map_now is None and sbp is not None and dbp is not None:
        map_now = (sbp + 2 * dbp) / 3
    hypotension = (sbp is not None and sbp < 90) or (map_now is not None and map_now < 65)
    if age is not None and age >= 65 and hypotension:
        support.append(_ecg_rule(ECG_CLINICIAN_SOURCE, "Age 65 or older with hypotension at triage "
                                                       "(systolic < 90 or MAP < 65): ECG at triage."))
    elif hypotension:
        support.append(_ecg_rule(ECG_PRACTICE_SOURCE, "Hypotension at triage (systolic < 90 or MAP < 65): ECG now."))
    if not any(e["statement_id"] for e in support):     # practice complaints only when no guideline trigger
        support += [_ecg_rule(ECG_PRACTICE_SOURCE, f"Chief complaint of {label}: ECG now.")
                    for label, pattern in ECG_PRACTICE_COMPLAINTS if pattern.search(complaint)]
    if hr is not None and (hr >= 120 or hr < 50):
        support.append(_ecg_rule(ECG_PRACTICE_SOURCE, f"Heart rate {hr}/min at triage (>= 120 or < 50): ECG now."))
    if ECG_ARRHYTHMIA.search(history):
        support.append(_ecg_rule(ECG_PRACTICE_SOURCE, "Known arrhythmia or pacemaker: ECG now."))
    if age is not None and age >= 65 and ECG_WEAK.search(complaint):
        support.append(_ecg_rule(ECG_PRACTICE_SOURCE, "Age 65 or older with weakness, fatigue or confusion: ECG now."))
    if support:
        return dict(reply, answer="recommend", supporting_evidence=support, decided_by="code_ecg_trigger")
    missing = []
    if sbp is None and map_now is None and hr is None:
        missing.append("triage vital signs (blood pressure, heart rate)")
    if age is None and ECG_WEAK.search(complaint):
        missing.append("age")
    if missing:
        return dict(reply, answer="indeterminate", decided_by="code_ecg_missing_input",
                    missing_information=[f"{m} (needed for the ECG triggers)" for m in missing])
    return dict(reply, answer="not_indicated", decided_by="code_ecg_no_trigger",
                opposing_evidence=[_ecg_rule(None, "No ECG trigger at T0 (no cardiac, stroke, syncope or "
                                                   "breathing complaint; no hypotension or abnormal heart rate; "
                                                   "no known arrhythmia). Left to the clinician.")])


# PY-214 (Yana, 2026-11-11, clinician review: Mike): W7 bedside cardiac/IVC ultrasound and W8 aortic imaging,
# decided in code from T0 information. W7: SSC statement 49 (dynamic measures to guide fluids) + Mike;
# W8: Mike only (no guideline in the knowledge graph covers abdominal aortic aneurysm).
POCUS_DONE = ECG_DONE
AAA_COMPLAINT = re.compile(r"syncop|faint|passed out|presyncop|near.?syncop|dizz|lighthead|abd|belly|back pain|"
                           r"flank|\bloc\b", re.I)
MIKE_SOURCE = "clinician panel rule (Mike, 2026-11-10)"


def _t0_hypotension(t0):
    v = t0.get("triage_vitals") or {}
    sbp, dbp, m = v.get("sbp"), v.get("dbp"), v.get("map")
    if m is None and sbp is not None and dbp is not None:
        m = (sbp + 2 * dbp) / 3
    if (sbp is not None and sbp < 90) or (m is not None and m < 65):
        return True, m, sbp
    if sbp is None and m is None:
        return None, m, sbp
    return False, m, sbp


def w78_code_decision(node_id: str, case: dict):
    """PY-214: W7 / W8 answered in code. Returns None for other nodes."""
    if node_id not in ("W7", "W8"):
        return None
    item = "pocus_cardiac_ivc" if node_id == "W7" else "aortic_imaging"
    reply = {"supporting_evidence": [], "opposing_evidence": [], "missing_information": [], "confidence_pct": None}
    status = get_investigation_status(case, item)
    if isinstance(status, str) and status.strip().lower() in POCUS_DONE:
        return dict(reply, answer="already_addressed", decided_by="code_already_addressed")
    t0 = patient_input(case)
    hypo, m, sbp = _t0_hypotension(t0)
    bp = f"systolic {sbp}" if sbp is not None else ""
    bp += (", " if bp and m is not None else "") + (f"MAP {m:.0f}" if m is not None else "")
    if node_id == "W7":
        shock = (case.get("agent1_context") or {}).get("shock_concern") not in (None, False, "no")
        if hypo or shock:
            finding = f"Hypotension at triage ({bp})" if hypo else "Agent 1 shock concern"
            return dict(reply, answer="recommend", decided_by="code_hypotension_or_shock", supporting_evidence=[
                {"statement_id": "stmt_049", "quote": STMTS["stmt_049"]["statement"],
                 "implication": f"{finding}: bedside cardiac and IVC ultrasound now to assess volume status and "
                                "cardiac function and guide fluids."},
                {"statement_id": None, "quote": None, "source": MIKE_SOURCE,
                 "implication": "Cardiac and IVC ultrasound to assess fluid status."}])
        if hypo is None:
            return dict(reply, answer="indeterminate", decided_by="code_missing_input",
                        missing_information=["triage blood pressure (needed for the ultrasound trigger)"])
        return dict(reply, answer="not_indicated", decided_by="code_no_trigger")
    complaint = str(t0.get("chief_complaint") or "")
    age = t0.get("age")
    if not AAA_COMPLAINT.search(complaint):
        return dict(reply, answer="not_indicated", decided_by="code_no_trigger")
    if age is None or hypo is None:
        return dict(reply, answer="indeterminate", decided_by="code_missing_input",
                    missing_information=[x for x, miss in (("age", age is None), ("triage blood pressure", hypo is None))
                                         if miss])
    if age >= 60 and hypo:
        return dict(reply, answer="recommend", decided_by="code_clinician_rule", supporting_evidence=[
            {"statement_id": None, "quote": None, "source": MIKE_SOURCE,
             "implication": f"Age {age} with hypotension at triage ({bp}) and a complaint of syncope, dizziness or "
                            "abdominal/back/flank pain: image the abdominal aorta now (bedside ultrasound) for a "
                            "possible abdominal aortic aneurysm."}])
    return dict(reply, answer="not_indicated", decided_by="code_no_trigger")


def run_case(
    case: dict,
    client,
    args,
):
    trace = []

    node_id = GRAPH["entry"]

    guard = 0

    plan = empty_plan()

    while (
        node_id in GRAPH["nodes"]
        and guard < 12
    ):
        guard += 1

        node = dict(
            GRAPH["nodes"][node_id],
            id=node_id,
        )

        materials_text = materials(node)

        prompt = user_prompt(
            node,
            case,
            materials_text,
        )

        reply = None

        failures = [
            "no_attempt"
        ]

        attempts = []

        tokens = 0

        stats = {
            "cited": 0,
            "uncited": 0,
        }

        max_attempts = GRAPH.get(
            "abstention",
            {},
        ).get(
            "max_model_attempts_per_node",
            2,
        )

        # Minimum-evidence pre-check (docs/MINIMUM_EVIDENCE.md): unknown required item ->
        # indeterminate without a model call.
        missing_evidence = minimum_evidence.missing("A2", node_id, case)
        if missing_evidence:
            reply = minimum_evidence.indeterminate_reply(missing_evidence)
            max_attempts = 0
        code_reply = None if missing_evidence else (w1_code_decision(node_id, case)
                                                    or w6_ecg_code_decision(node_id, case)    # PY-210
                                                    or w78_code_decision(node_id, case))      # PY-214
        if code_reply is not None:
            reply = code_reply
            max_attempts = 0
            attempts.append({"attempt": 0, "ok": True, "failures": [], "raw": None,
                             "source": code_reply["decided_by"]})

        for attempt in range(
            max_attempts
        ):

            if attempt == 0:
                system_prompt = SYSTEM

            else:
                system_prompt = (
                    SYSTEM
                    + "\n\n"
                    + "Your previous reply was rejected: "
                    + "; ".join(failures)
                    + "\n"
                    + (
                        "Correct only those validation "
                        "failures. Copy quotes "
                        "character-for-character from "
                        "the supplied statements and "
                        "use only statement ids that "
                        "appear in this node's scope."
                    )
                )

            if args.dry_run:
                raw = stub(
                    node,
                    case,
                )
                tok = 0

            else:
                raw, tok = call_model(
                    client,
                    args.model,
                    system_prompt,
                    prompt,
                    args.temperature,
                    args.seed,
                )

            tokens += tok or 0

            candidate = normalize_statement_ids(parse_json(raw), node)   # PY-215

            if candidate is None:

                ok = False

                failures = [
                    "unparseable_json"
                ]

                stats = {}

            else:

                (
                    ok,
                    failures,
                    stats,
                ) = validate(
                    candidate,
                    node,
                    materials_text,
                )

            attempts.append(
                {
                    "attempt": attempt,
                    "ok": ok,
                    "failures": failures,
                    "raw": raw,
                }
            )

            if ok:
                reply = candidate
                break

        step = {
            "node": node_id,
            "title": node["title"],
            "item": node["item"],
            "question": node["question"],
            "scope": node["scope"],
            "attempts": attempts,
            "tokens": tokens,
            "upstream_recognition": upstream_recognition_context(case),
        }
        if missing_evidence:
            step["minimum_evidence_missing"] = missing_evidence

        # second failure => whole Agent 2 abstains
        if reply is None:

            step["outcome"] = "abstained"

            trace.append(step)

            return {
                "case_id": case.get(
                    "case_id"
                ),
                "terminal": "ABSTAIN",
                "status": "abstain",
                "result": {
                    "agent": GRAPH["agent"],
                    "status": "abstain",
                    "workup_plan": None,
                },
                "trace": trace,
            }

        step.update(
            {
                "answer": reply["answer"],
                "reply": reply,
                "ungrounded": stats.get(
                    "uncited",
                    0,
                ),
            }
        )

        trace.append(step)

        # accumulate before moving on
        accumulate(
            plan,
            node_id,
            node,
            reply,
        )

        next_node = node[
            "transitions"
        ][
            reply["answer"]
        ]

        node_id = next_node

    # ------------------------------------------------------------
    # terminal
    # ------------------------------------------------------------

    if node_id not in GRAPH["terminals"]:

        return {
            "case_id": case.get(
                "case_id"
            ),
            "terminal": "ROUTING_ERROR",
            "status": "error",
            "result": {
                "agent": GRAPH["agent"],
                "status": "error",
                "detail": (
                    f"Unknown terminal: "
                    f"{node_id!r}"
                ),
            },
            "trace": trace,
        }

    terminal = GRAPH["terminals"][
        node_id
    ]

    return {
        "case_id": case.get(
            "case_id"
        ),
        "terminal": node_id,
        "status": terminal["status"],
        "result": {
            "agent": GRAPH["agent"],
            "status": terminal[
                "status"
            ],
            "decision_time": "T0",
            "output_kind": "workup_recommendation",
            "workup_plan": plan,
            "upstream_recognition": upstream_recognition_context(case),
        },
        "trace": trace,
    }


# ---------------------------------------------------------------------
# CLI / main
# ---------------------------------------------------------------------

def load_cases(path: pathlib.Path):
    data = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(data, list):
        raise ValueError(
            "Agent 2 infile must contain "
            "a JSON list of cases."
        )

    return data


def load_env():
    env_path = paths.ROOT / ".env"

    if not env_path.exists():
        return

    for line in env_path.read_text(
        encoding="utf-8"
    ).splitlines():

        line = line.strip()

        if (
            not line
            or line.startswith("#")
            or "=" not in line
        ):
            continue

        key, value = line.split(
            "=",
            1,
        )

        os.environ.setdefault(
            key.strip(),
            value.strip(),
        )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--infile",
        required=True,
        help=(
            "Agent 2 T0 input JSON file."
        ),
    )

    parser.add_argument(
        "--out",
        default=str(
            paths.DATA
            / "agent2_run.json"
        ),
    )

    parser.add_argument(
        "--model",
        default="claude-sonnet-5-5",
    )

    parser.add_argument(
        "--base-url",
        default=None,
        help=(
            "Set for vLLM / local "
            "OpenAI-compatible servers."
        ),
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=7,
    )

    parser.add_argument(
        "--dry-run",

        action="store_true",
    )

    parallel.add_workers_argument(parser)

    args = parser.parse_args()

    infile = pathlib.Path(
        args.infile
    )

    if not infile.exists():
        sys.exit(
            f"Input file not found: "
            f"{infile}"
        )

    cases = load_cases(
        infile
    )

    client = None

    if not args.dry_run:

        load_env()

        if not os.environ.get(
            "OPENAI_API_KEY"
        ):
            sys.exit(
                "OPENAI_API_KEY not set "
                "(put it in .env in the repository root)"
            )

        from openai import OpenAI

        client = (
            OpenAI(
                base_url=args.base_url
            )
            if args.base_url
            else OpenAI()
        )

    start = time.time()

    results = parallel.run_cases(
        cases,
        lambda case: run_case(case, client, args),
        workers=getattr(args, "workers", 1),
        progress=False,
    )

    for case, result in zip(cases, results):

        plan = (
            result.get(
                "result",
                {},
            ).get(
                "workup_plan"
            )
        )

        if plan is None:

            print(
                f"[{case.get('case_id', '?')}] -> ABSTAIN"
            )

        else:

            def items(group):
                return [
                    x["item"]
                    for x in plan[group]
                ]

            print(
                f"[{case.get('case_id', '?')}]"
                f"\n  recommend:       {items('recommendations')}"
                f"\n  addressed:       {items('already_addressed')}"
                f"\n  not_indicated:   {items('not_indicated')}"
                f"\n  indeterminate:   {items('indeterminate')}"
            )

    meta = {
        "agent": GRAPH["agent"],
        "graph_version": GRAPH[
            "version"
        ],
        "guideline": GRAPH[
            "guideline"
        ],
        "model": args.model,
        "dry_run": args.dry_run,
        "infile": str(infile),
        "n_cases": len(cases),
        "sampling": {
            "temperature_requested":
                args.temperature,
            "temperature_accepted":
                CAPS["temperature"],
            "seed_requested":
                args.seed,
            "seed_accepted":
                CAPS["seed"],
            "model_snapshots":
                sorted(
                    MODEL_SNAPSHOTS
                ),
            "system_fingerprints":
                sorted(
                    FINGERPRINTS
                ),
        },
        "seconds": round(
            time.time() - start,
            1,
        ),
    }

    output_path = pathlib.Path(
        args.out
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path.write_text(
        json.dumps(
            {
                "meta": meta,
                "results": results,
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )

    print(
        f"\n-> {output_path} "
        f"({meta['seconds']}s)"
    )


if __name__ == "__main__":
    main()
