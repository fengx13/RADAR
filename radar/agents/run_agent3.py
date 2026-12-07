#!/usr/bin/env python3
"""
Agent 3 - Initial treatment at a longitudinal reassessment checkpoint.

Workflow:
    TX1 antimicrobial timing
    -> TX2 fluids
    -> TX3 vasopressors
    -> TX4 MAP target
    -> TX5-TX10 conditional (PY-199): coverage, crystalloid type, vasopressor agent,
       corticosteroids, source control, serial lactate
    -> TREATMENT_COMPLETE

Engineering pattern:
  1. code controls traversal
  2. node-scoped guideline injection
  3. closed-set model answers
  4. V1 / V2 / V3 validation
  5. one repair retry, then abstain
  6. accumulate node decisions into one treatment plan

Dry run:
    python agents/run_agent3.py \
        --infile agent3_synthetic_cases.json \
        --dry-run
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
from radar.agents.agent3_citations import CITATION_CONTRACT, bind_evidence_quotes, citation_reference_contract
from radar.common import paths
from radar.common.guideline_library import extra_statements
from radar.common.confidence import check_and_label
from radar.common import minimum_evidence


# ---------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------

HERE = pathlib.Path(__file__).resolve().parent
ROOT = paths.ROOT
GRAPH_PATH = paths.GRAPH / "agent3_decision_graph.json"
STATEMENTS_PATH = paths.PARSED / "ssc2026_statements.json"

GRAPH = json.loads(
    GRAPH_PATH.read_text(encoding="utf-8")
)

STMTS = {
    s["id"]: s
    for s in json.loads(
        STATEMENTS_PATH.read_text(encoding="utf-8")
    )
}
# Non-SSC guidelines (KDIGO 2012 AKI, ...), see common/guideline_library.py.
STMTS.update(extra_statements())


# ---------------------------------------------------------------------
# system prompt
# ---------------------------------------------------------------------

SYSTEM = """
You are one node of a guideline-grounded initial treatment system
for sepsis in the emergency department.

Your output is a treatment recommendation. It is not evidence that treatment
was administered, remains active, was completed, or produced a response.

You are shown:

(a) the patient state available by the current checkpoint cutoff,
(b) relevant treatment already provided by that cutoff, and
(c) the complete verbatim guideline statements available to THIS node.

You must answer ONLY the current node question.

Rules:

- `answer` must be exactly one of the allowed values.
- Use only patient information available by the current checkpoint cutoff.
- Do not use future information or outcomes.
- Do not invent treatments outside the current node decision.
- Do not infer septic shock or hypoperfusion solely from one abnormal value.
- Consider both evidence supporting treatment and evidence arguing against it.
- Avoid unnecessary treatment when the available evidence does not support it.
- If a treatment has already been given, use that information only as part of
  the current checkpoint patient state; do not automatically recommend repeating it.
- Do not use a guideline recommendation as evidence that the patient's clinical
  condition is actually present.

Citation rules:

- Every cited statement id must be inside the current node scope.
- Select its exact quote_ref from the supplied lookup options and return quote=null.
- Code inserts the selected verbatim text before the unchanged V1/V2/V3 checks.
- Citation lookup establishes text provenance, not clinical applicability.
- Legacy free-text quotes must still be verbatim; conflicting text is rejected,
  never silently corrected by selecting a quote_ref.
- If reasoning has no directly supporting statement in the supplied scope,
  use statement_id=null, quote_ref=null and quote=null.
- Never invent a citation.

Return ONE JSON object and nothing else:

{
  "answer": "<one of the allowed values>",
  "supporting_evidence": [
    {
      "patient_finding": "...",
      "statement_id": "stmt_00X",
      "quote_ref": "statement",
      "quote": null,
      "implication": "..."
    }
  ],
  "opposing_evidence": [
    {
      "patient_finding": "...",
      "statement_id": null,
      "quote_ref": null,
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

def materials(node):
    blocks = []

    for sid in node["scope"]:

        if sid not in STMTS:
            raise KeyError(
                f"{sid} missing from statement library"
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
            block.append(
                f"Remark: {remark}"
            )

        blocks.append(
            "\n".join(block)
        )

    return "\n\n".join(blocks)


def patient_input(case):
    return strip_inference_forbidden(case.get("input", {}), exclude_temporal_audit=True)


def checkpoint_context(case):
    safe = patient_input(case)
    state = safe.get("checkpoint_state") or safe.get("T1_state") or {}
    checkpoint = safe.get("checkpoint") or {}
    return {
        "checkpoint_id": state.get("checkpoint_id", checkpoint.get("checkpoint_id", "T1")),
        "information_cutoff": state.get(
            "information_cutoff",
            checkpoint.get("cutoff_time", state.get("as_of_time", "T1")),
        ),
    }


def citation_copy_contract(node):
    return citation_reference_contract(node, STMTS)


def user_prompt(node, case, materials_text):

    return (
        "GUIDELINE STATEMENTS AVAILABLE AT THIS NODE\n"
        + "=" * 60
        + "\n"
        + citation_copy_contract(node)
        + "\n\n"

        + "PATIENT AT CURRENT REASSESSMENT CHECKPOINT\n"
        + "=" * 60
        + "\n"
        + json.dumps(
            prompt_view(patient_input(case)),  # PY-186: no bookkeeping metadata
            ensure_ascii=False,
            separators=(",", ":"),  # PY-185: compact
        )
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

def normalise(text):

    text = (text or "")

    text = (
        text.replace("“", '"')
        .replace("”", '"')
        .replace("’", "'")
    )

    return re.sub(
        r"\s+",
        " ",
        text,
    ).strip().lower()


def validate(reply, node, materials_text):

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

    # schema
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

    scope = set(
        node["scope"]
    )

    # haystack = normalise(
    #     materials_text
    # )

    # V2 + V3
    for field in (
        "supporting_evidence",
        "opposing_evidence",
    ):

        evidence = (
            reply.get(field)
            or []
        )

        if not isinstance(
            evidence,
            list,
        ):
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

            sid = ev.get(
                "statement_id"
            )

            quote = ev.get(
                "quote"
            )

            # uncited reasoning is allowed
            if sid is None and quote is None:
                stats["uncited"] += 1
                continue

            stats["cited"] += 1

            if sid is None or quote is None:
                failures.append(
                    f"V2V3_incomplete_citation:"
                    f"{field}:{sid}"
                )
                continue

            # V2
            if sid not in scope:
                failures.append(
                    f"V2_out_of_scope:"
                    f"{field}:{sid}"
                )

            # V3
            # V3
            if sid in STMTS:

                specific_text = STMTS[sid]["statement"]

                for remark in STMTS[sid].get("remarks") or []:
                    specific_text += "\n" + remark

                if normalise(quote) not in normalise(specific_text):

                    failures.append(
                        f"V3_quote_not_verbatim:"
                        f"{field}:{sid}"
                    )

    return (
        not failures,
        failures,
        stats,
    )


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

    if (
        temperature is not None
        and CAPS["temperature"]
    ):
        kwargs[
            "temperature"
        ] = temperature

    if (
        seed is not None
        and CAPS["seed"]
    ):
        kwargs["seed"] = seed

    kwargs.update(model_usage.request_options())

    while True:

        try:

            response = (
                client
                .chat
                .completions
                .create(**kwargs)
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
                f"[note] {model} does not "
                f"accept {dropped}; "
                f"continuing without it."
            )

    model_usage.record(sys.modules[__name__], response)
    fingerprint = getattr(
        response,
        "system_fingerprint",
        None,
    )

    if fingerprint:
        FINGERPRINTS.add(
            fingerprint
        )

    returned_model = getattr(response, "model", None)
    if returned_model:
        MODEL_SNAPSHOTS.add(returned_model)

    tokens = (
        response.usage.total_tokens
        if response.usage
        else None
    )

    return (
        response
        .choices[0]
        .message
        .content,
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
DRY_RUN_BASIS = {
    "TX1": {
        "within_1h": "stmt_016",
        "within_3h": "stmt_018",
        "defer_and_monitor": "stmt_020",
        "not_indicated": None,
    },

    "TX2": {
        "give": "stmt_010",
        "withhold": None,
    },

    "TX3": {
        "start": ["stmt_011", "stmt_053"],
        "hold": [],
    },

    "TX4": {
        "target_65": "stmt_013",
        "target_60_65": "stmt_014",
        "not_applicable": None,
    },

    # PY-199 conditional nodes
    "TX5": {"mdr_and_anaerobes": ["stmt_025", "stmt_029"], "mdr_only": "stmt_025",
            "anaerobes_only": "stmt_029", "neither": ["stmt_026", "stmt_028"], "indeterminate": None},
    "TX6": {"balanced_crystalloid": "stmt_044", "saline": None, "indeterminate": None},
    "TX7": {"norepinephrine": "stmt_053", "norepinephrine_plus_vasopressin": ["stmt_053", "stmt_056"],
            "indeterminate": None},
    "TX8": {"give": "stmt_079", "withhold": None},
    "TX9": {"needed": "stmt_024", "not_needed": None, "indeterminate": None},
    "TX10": {"recommend": "stmt_051", "not_needed": None},
}
def stub(node, case):
    """
    Structural dry-run only.

    Uses explicit synthetic expected states to exercise:
      - graph traversal
      - validation
      - accumulation

    Does NOT represent clinical model reasoning.
    """

    expected = (
        case.get("dry_run_answers", {})
        .get(node["id"])
    )

    if expected not in node["allowed_answers"]:
        expected = node[
            "allowed_answers"
        ][0]

    # sid = node["scope"][0]
    basis = DRY_RUN_BASIS[node["id"]].get(expected)

    if basis is None:
        basis = []

    elif isinstance(basis, str):
        basis = [basis]

    if basis:

        supporting_evidence = []

        for sid in basis:

            supporting_evidence.append(
                {
                    "patient_finding": "synthetic dry-run state",
                    "statement_id": sid,
                    "quote": STMTS[sid]["statement"],
                    "implication": "dry-run guideline mapping test"
                }
            )

    else:

        supporting_evidence = [
            {
                "patient_finding": "synthetic dry-run state",
                "statement_id": None,
                "quote": None,
                "implication": (
                    "Dry-run negative or not-applicable decision; "
                    "no guideline statement is claimed as direct support."
                )
            }
        ]
    # response = {
    #     "answer": expected,

    #     "supporting_evidence": [
    #         {
    #             "patient_finding":
    #                 "synthetic dry-run state",

    #             "statement_id":
    #                 sid,

    #             "quote":
    #                 STMTS[sid]["statement"],

    #             "implication":
    #                 "dry-run placeholder used "
    #                 "to test Agent 3 pipeline"
    #         }
    #     ],

    #     "opposing_evidence": [],

    #     "missing_information": [],

    #     "confidence": "low",
    # }
    response = {
        "answer": expected,

        "supporting_evidence": supporting_evidence,

        "opposing_evidence": [],

        "missing_information": [],

        "confidence_pct": 50,
    }

    return json.dumps(
        response,
        ensure_ascii=False,
    )


# ---------------------------------------------------------------------
# treatment plan accumulation
# ---------------------------------------------------------------------

def empty_plan():

    return {
        "antimicrobial_timing": None,
        "fluids": None,
        "vasopressors": None,
        "map_target": None,
        # PY-199: conditional nodes TX5-TX10 ("not_asked" when their condition does not hold)
        "antimicrobial_coverage": None,
        "fluid_type": None,
        "vasopressor_agent": None,
        "corticosteroids": None,
        "source_control": None,
        "repeat_lactate": None,
    }


def cited_basis(reply):

    ids = []

    for field in (
        "supporting_evidence",
        "opposing_evidence",
    ):

        for ev in (
            reply.get(field)
            or []
        ):

            sid = ev.get(
                "statement_id"
            )

            if (
                sid is not None
                and sid not in ids
            ):
                ids.append(
                    sid
                )

    return ids


def accumulate(
    plan,
    node_id,
    node,
    reply,
):

    answer = reply["answer"]

    mapping = (
        node["decision_mapping"][
            answer
        ]
    )

    basis = cited_basis(
        reply
    )

    if node_id == "TX1":

        plan[
            "antimicrobial_timing"
        ] = {
            "decision": answer,
            "node": node_id,
            "basis": basis,
            **mapping,
        }

    elif node_id == "TX2":

        plan["fluids"] = {
            "decision": answer,
            "node": node_id,
            "basis": basis,
            **mapping,
        }

    elif node_id == "TX3":

        plan["vasopressors"] = {
            "decision": answer,
            "node": node_id,
            "basis": basis,
            **mapping,
        }

    elif node_id == "TX4":

        plan["map_target"] = {
            "decision": answer,
            "node": node_id,
            "basis": basis,
            **mapping,
        }

    elif node.get("plan_field"):   # PY-199: TX5-TX10

        plan[node["plan_field"]] = {
            "decision": answer,
            "node": node_id,
            "basis": basis,
            **mapping,
        }


def node_condition(node, plan, case):
    """PY-199: TX5-TX10 are asked only when their graph condition (ask_when) holds; decided in code from the
    plan so far and the checkpoint input. Returns (asked, reason_if_not_asked)."""
    when = node.get("ask_when")
    if when is None:
        return True, None
    inp = case.get("input") or {}
    a1 = inp.get("agent1_result") or {}

    def decision(field):
        return (plan.get(field) or {}).get("decision")

    if when == "tx1_recommends_antimicrobials":
        asked = decision("antimicrobial_timing") in ("within_1h", "within_3h")
    elif when == "tx2_gives_fluids":
        asked = decision("fluids") == "give"
    elif when == "tx3_starts_vasopressor":
        asked = decision("vasopressors") == "start"
    elif when == "r1_infection_yes":
        asked = inp.get("agent1_infection_evidence") == "yes"
    elif when == "lactate_elevated_or_shock":
        lactate = ((inp.get("checkpoint_state") or {}).get("labs") or {}).get("lactate_initial") or {}
        try:
            high = lactate.get("status") == "resulted" and float(lactate.get("value")) > 2
        except (TypeError, ValueError):
            high = False
        asked = high or a1.get("shock_concern") not in (False, None, "no")
    else:
        raise ValueError(f"unknown ask_when condition: {when!r}")
    return asked, None if asked else f"condition {when} not met"


# ---------------------------------------------------------------------
# graph walk
# ---------------------------------------------------------------------

def _tx1_reply(answer, sid, finding, implication, decided_by, missing=None, review=False):
    reply = {
        "answer": answer,
        "supporting_evidence": [{
            "patient_finding": finding, "statement_id": sid, "quote_ref": sid, "quote": STMTS[sid]["statement"],
            "implication": implication, "quote_source": "deterministic_statement_lookup"}],
        "opposing_evidence": [],
        "missing_information": list(missing or []),
        "decided_by": decided_by,
    }
    if review:
        reply["clinician_review"] = True
    return reply


SHOCK_LOW_RISK = 0.2   # PY-219: chosen by Yana on the 600 development visits
INFECTION_LOW = 0.3    # PY-220: suspected-infection model; read off the 600 development visits
SEPSIS_RISK_OVERRIDE = 0.5   # PY-221: a Sepsis-3 risk at or above this keeps the infection gate off
INFECTION_LOW_LATE = 0.5     # PY-223: from 3 h (results available) the infection gate uses 0.5


def tx1_subgroup_decision(case):
    """PY-218 (Yana, 2026-12-01): antimicrobial timing by patient group, recomputed at every checkpoint from
    Agent 1's latest result (tier after the risk-model assistant, shock concern, R1 infection evidence, R3
    alternative ranking). Returns None only for shock concern with R1 "no" and no alternative judged more
    likely, which the model still answers.
      infection model < 0.3, shock not confirmed, shock or possible (PY-220) -> defer (review if shock) (stmt_019);
        not when the Sepsis-3 risk is >= 0.5 (PY-221)
      shock concern not confirmed, R1 indeterminate, risk < 0.2 (PY-219) -> defer, clinician review (stmt_019)
      shock concern, infection not excluded (R1 yes / indeterminate)      -> within 1 h        (stmt_016)
      shock concern, R1 no, alternative judged more likely                 -> defer, clinician review (stmt_019)
      probable / definite without shock                                    -> within 1 h        (stmt_017)
      possible without shock, R1 yes, Sepsis-3 risk < 0.1 and infection < 0.5 (PY-224) -> defer (stmt_018)
      possible without shock, R1 yes                                       -> within 3 h        (stmt_018)
      possible without shock, R1 indeterminate / no                        -> defer, reassess   (stmt_018)
      unlikely without shock                                               -> defer and monitor (stmt_020)"""
    inp = case.get("input") or {}
    a1 = inp.get("agent1_result") or {}
    infection = inp.get("agent1_infection_evidence")
    tier = a1.get("tier")
    shock = a1.get("shock_concern") not in (False, None, "no")
    alt_more = case.get("agent1_alternative_rank") == "alternative_more_likely"
    score = (a1.get("risk_floor") or {}).get("score")
    confirmed = a1.get("shock_confirmation") in ("confirmed_repeat_map", "confirmed_lactate")
    p_inf = (a1.get("infection_model") or {}).get("score")
    cutoff = ((inp.get("checkpoint") or {}).get("cutoff_time"))
    inf_low = INFECTION_LOW_LATE if isinstance(cutoff, (int, float)) and cutoff >= 3 else INFECTION_LOW
    if (isinstance(p_inf, (int, float)) and p_inf < inf_low and not confirmed
            and not (isinstance(score, (int, float)) and score >= SEPSIS_RISK_OVERRIDE)   # PY-221
            and (shock or tier == "possible_sepsis")):
        # PY-220 (Yana, 2026-12-01): low structured likelihood of infection; a confirmed hypotension keeps the 1 h rule
        return _tx1_reply("defer_and_monitor", "stmt_019",
                          f"Agent 1 tier {tier}, shock concern {shock}; structured likelihood of infection {p_inf:.2f} "
                          f"(< {inf_low}); evidence to suspect infection (R1) = {infection}",
                          "Infection is not likely on the information available: assess infectious vs non-infectious "
                          "causes rapidly and decide on antimicrobials at the next checkpoint"
                          + ("; repeat the blood pressure and treat the cause of shock now" if shock else "")
                          + " (code rule, PY-220).", "code_group_low_infection_likelihood",
                          missing=["evidence of an infectious source"], review=shock)
    if (shock and infection == "indeterminate" and not confirmed and isinstance(score, (int, float))
            and score < SHOCK_LOW_RISK):
        # PY-219 (Yana, 2026-12-01): shock concern without established infection and a low structured
        # Sepsis-3 risk; a confirmed hypotension (repeat MAP < 65 or lactate >= 2) keeps the 1 h rule
        return _tx1_reply("defer_and_monitor", "stmt_019",
                          f"Agent 1 shock concern not confirmed; evidence to suspect infection (R1) indeterminate; "
                          f"structured Sepsis-3 risk {score:.2f} (< {SHOCK_LOW_RISK})",
                          "Possible non-infectious shock: repeat the blood pressure and treat the cause now; assess "
                          "infectious vs non-infectious causes rapidly and decide on antimicrobials at the next "
                          "checkpoint (code rule, PY-219).", "code_group_shock_low_sepsis_risk",
                          missing=["repeat blood pressure", "lactate", "evidence of an infectious source"], review=True)
    if shock and infection in ("yes", "indeterminate") and not (alt_more and infection != "yes"):
        return _tx1_reply("within_1h", "stmt_016", f"Agent 1 shock concern; evidence to suspect infection (R1) = {infection}",
                          "Possible septic shock: antimicrobials immediately, ideally within 1 h (code rule, PY-218).",
                          "code_group_shock")
    if shock and infection == "no" and alt_more:
        return _tx1_reply("defer_and_monitor", "stmt_019",
                          "Agent 1 shock concern; no evidence to suspect infection (R1 = no); a non-infectious "
                          "alternative judged more likely (R3)",
                          "Treat the likely non-infectious cause of shock now; empirical antimicrobials are deferred "
                          "and the decision is flagged for the clinician (code rule, PY-218).",
                          "code_group_shock_noninfectious", review=True)
    if shock:
        return None
    if tier in ("probable_sepsis", "definite_sepsis"):
        return _tx1_reply("within_1h", "stmt_017", f"Agent 1 tier {tier} without shock",
                          "Probable or definite sepsis: antimicrobials immediately, ideally within 1 h (code rule, PY-218).",
                          "code_group_probable")
    if (tier == "possible_sepsis" and infection == "yes" and isinstance(score, (int, float)) and score < 0.1
            and isinstance(p_inf, (int, float)) and p_inf < 0.5):
        # PY-224 (Yana, 2026-12-03): possible without shock, R1 yes, but both structured models low
        return _tx1_reply("defer_and_monitor", "stmt_018",
                          f"Agent 1 tier possible_sepsis without shock; R1 = yes; structured Sepsis-3 risk {score:.2f} "
                          f"(< 0.1) and likelihood of infection {p_inf:.2f} (< 0.5)",
                          "Both structured estimates are low: continue rapid investigation and decide on antimicrobials at "
                          "the next checkpoint if concern for infection persists (code rule, PY-224).",
                          "code_group_possible_low_risk", missing=["evidence of an infectious source"])
    if tier == "possible_sepsis" and infection == "yes":
        return _tx1_reply("within_3h", "stmt_018", "Agent 1 tier possible_sepsis without shock; R1 = yes",
                          "Possible sepsis with concern for infection: antimicrobials within 3 h if concern persists "
                          "after rapid investigation (code rule, PY-218).", "code_group_possible_infection")
    if tier == "possible_sepsis":
        return _tx1_reply("defer_and_monitor", "stmt_018",
                          f"Agent 1 tier possible_sepsis without shock; R1 = {infection!r}, not yes",
                          "Concern for infection is not established; continue rapid investigation and reassess at "
                          "the next checkpoint (code rule, PY-218).", "code_group_possible_no_infection_evidence",
                          missing=["evidence that infection is the suspected cause (Agent 1 R1)"])
    if tier == "unlikely_sepsis":
        return _tx1_reply("defer_and_monitor", "stmt_020", "Agent 1 tier unlikely_sepsis without shock",
                          "Low likelihood of sepsis without shock: defer antimicrobials while monitoring closely "
                          "(code rule, PY-218).", "code_group_unlikely")
    return None


def tx1_code_decision(node_id, case):
    """PY-170/171 (ISSUES A3-1, option A chosen by Yana 2026-10-26): for possible sepsis without shock,
    TX1 is "defer_and_monitor" in code unless Agent 1 answered R1 (evidence to suspect infection) "yes".
    The TX1 rule already reads "within_3h only after a time-limited rapid investigation if concern for
    infection persists"; R1 is that concern. Otherwise the model answers TX1 as before."""
    if node_id == "TX1" and case.get("tx1_policy") == "subgroups":   # PY-218
        reply = tx1_subgroup_decision(case)
        if reply is not None:
            return reply
    if node_id != "TX1":
        return None
    inp = case.get("input") or {}
    a1 = inp.get("agent1_result") or {}
    infection = inp.get("agent1_infection_evidence")
    shock = a1.get("shock_concern") not in (False, None, "no")
    if shock and infection == "yes":
        # PY-173 (Sheldon's review item B): shock concern with evidence to suspect infection is at least
        # possible septic shock, for which the TX1 rule and stmt_016 give antimicrobials within 1 h.
        sid = "stmt_016"
        return {
            "answer": "within_1h",
            "supporting_evidence": [{
                "patient_finding": "Agent 1 shock concern (R4) with evidence to suspect infection (R1 = yes)",
                "statement_id": sid, "quote_ref": sid, "quote": STMTS[sid]["statement"],
                "implication": "Possible septic shock: antimicrobials within 1 h (code rule).",
                "quote_source": "deterministic_statement_lookup"}],
            "opposing_evidence": [],
            "missing_information": [],
            "decided_by": "code_shock_with_infection_evidence",
        }
    if a1.get("tier") != "possible_sepsis" or shock:
        return None
    if infection == "yes":
        return None
    sid = "stmt_018"
    return {
        "answer": "defer_and_monitor",
        "supporting_evidence": [{
            "patient_finding": (f"Agent 1 tier possible_sepsis without shock; evidence to suspect infection "
                                f"(R1) = {infection!r}, not yes"),
            "statement_id": sid, "quote_ref": sid, "quote": STMTS[sid]["statement"],
            "implication": "Concern for infection is not established; continue rapid investigation and "
                           "reassess at the next checkpoint (code rule).",
            "quote_source": "deterministic_statement_lookup"}],
        "opposing_evidence": [],
        "missing_information": ["evidence that infection is the suspected cause (Agent 1 R1)"],
        "decided_by": "code_possible_without_infection_evidence",
    }


def tx3_code_decision(node_id, case):
    """PY-213 (Yana, 2026-11-11, clinician review: Dave): TX3 answers "start" (norepinephrine) in code when
    hypotension persists: MAP < 65 at this checkpoint and at the previous reading, or MAP < 65 after the
    initial 30 mL/kg bolus is recorded as complete (SSC statement 11: fluids, then vasopressors if hypotension
    persists; one low reading alone is left to the model, PY-207). Otherwise the model answers as before."""
    if node_id != "TX3":
        return None
    d = lambda x: x if isinstance(x, dict) else {}
    state = d(d(case.get("input")).get("checkpoint_state"))
    trend = d(d(state.get("vitals_trend")).get("map"))
    previous = trend.get("previous") if trend.get("previous_time") != trend.get("latest_time") else None
    fluid_done = d(d(state.get("resuscitation")).get("initial_fluid_30ml_per_kg")).get("completed")
    try:
        map_now = float(d(state.get("vitals")).get("map"))
        previous = None if previous is None else float(previous)
    except (TypeError, ValueError):
        return None
    if map_now >= 65:
        return None
    if fluid_done is True:
        finding = f"MAP {map_now:.0f} mm Hg after the initial 30 mL/kg crystalloid bolus"
    elif previous is not None and previous < 65:
        finding = f"MAP {map_now:.0f} mm Hg, previous reading {previous:.0f} mm Hg (persistent hypotension)"
    else:
        return None
    sid = "stmt_011"
    age = d(case.get("input")).get("age")
    note = (" For age 65 or older SSC statement 14 suggests an initial MAP range of 60-65 mm Hg."
            if isinstance(age, (int, float)) and age >= 65 else "")
    return {
        "answer": "start",
        "supporting_evidence": [{
            "patient_finding": finding,
            "statement_id": sid, "quote_ref": sid, "quote": STMTS[sid]["statement"],
            "implication": ("Hypotension persists: start norepinephrine (peripheral access is acceptable); if the "
                            "30 mL/kg bolus is not yet complete, give it at the same time (code rule)." + note),
            "quote_source": "deterministic_statement_lookup"}],
        "opposing_evidence": [],
        "missing_information": [] if fluid_done is True else ["volume of IV fluid given so far"],
        "decided_by": "code_persistent_hypotension",
    }


def run_case(
    case,
    client,
    args,
):

    trace = []

    node_id = GRAPH[
        "entry"
    ]

    guard = 0

    plan = empty_plan()

    while (
        node_id in GRAPH["nodes"]
        and guard < 12
    ):

        guard += 1

        node = dict(
            GRAPH["nodes"][
                node_id
            ],
            id=node_id,
        )

        asked, why_not = node_condition(node, plan, case)
        if not asked:   # PY-199: conditional node skipped in code, no model call and no trace step
            plan[node["plan_field"]] = {"decision": "not_asked", "node": node_id, "basis": [],
                                        "condition": node["ask_when"], "reason": why_not}
            node_id = node["skip_to"]
            continue

        materials_text = (
            materials(node)
        )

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

        max_attempts = (
            GRAPH
            .get("abstention", {})
            .get(
                "max_model_attempts_per_node",
                2,
            )
        )

        # Minimum-evidence pre-check (docs/MINIMUM_EVIDENCE.md): unknown required item ->
        # Agent 3 abstains with the item named, without a model call.
        missing_evidence = minimum_evidence.missing("A3", node_id, case)
        if missing_evidence:
            trace.append({"node": node_id, "title": node["title"], "question": node["question"],
                          "scope": node["scope"], "attempts": [], "tokens": 0, "outcome": "abstained",
                          "minimum_evidence_missing": missing_evidence})
            return {"case_id": case.get("case_id"), "terminal": "ABSTAIN", "status": "abstain",
                    "result": {"agent": GRAPH["agent"], "status": "abstain", "treatment_plan": None,
                               "abstain_reason": "minimum_evidence_missing",
                               "missing_information": missing_evidence},
                    "trace": trace}

        code_reply = tx1_code_decision(node_id, case) or tx3_code_decision(node_id, case)   # PY-213
        if code_reply is not None:
            reply = code_reply
            attempts.append({"attempt": 0, "ok": True, "failures": [], "raw": None,
                             "source": code_reply["decided_by"]})
        for attempt in range(
            max_attempts
        ):
            if code_reply is not None:                # PY-171: TX1 answered in code, no model call
                break

            if attempt == 0:

                system_prompt = (
                    SYSTEM
                )

            else:

                system_prompt = (
                    SYSTEM
                    + "\n\n"
                    + "Your previous reply "
                    + "was rejected: "
                    + "; ".join(
                        failures
                    )
                    + "\n"
                    + (
                        "Correct only the "
                        "validation failures. "
                        "Use only allowed "
                        "answers and select a scoped "
                        "statement_id/quote_ref with quote=null. "
                        "Do not rewrite guideline text."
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

            tokens += (
                tok or 0
            )

            candidate = (
                parse_json(raw)
            )
            candidate, quote_bindings, binding_failures = bind_evidence_quotes(candidate, node, STMTS)

            if candidate is None:

                ok = False

                failures = binding_failures or [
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
                    "attempt":
                        attempt,

                    "ok":
                        ok,

                    "failures":
                        failures,

                    "raw":
                        raw,
                    "citation_contract": CITATION_CONTRACT,
                    "quote_bindings": quote_bindings,
                }
            )

            if ok:
                reply = candidate
                break

        step = {
            "node": node_id,
            "title":
                node["title"],
            "question":
                node["question"],
            "scope":
                node["scope"],
            "attempts":
                attempts,
            "tokens":
                tokens,
        }

        if reply is None:

            step[
                "outcome"
            ] = "abstained"

            trace.append(
                step
            )

            return {
                "case_id":
                    case.get(
                        "case_id"
                    ),

                "terminal":
                    "ABSTAIN",

                "status":
                    "abstain",

                "result": {
                    "agent":
                        GRAPH["agent"],

                    "status":
                        "abstain",

                    "treatment_plan":
                        None,
                },

                "trace":
                    trace,
            }

        if reply.get("decided_by"):
            step["decided_by"] = reply["decided_by"]
        step.update(
            {
                "answer":
                    reply["answer"],

                "reply":
                    reply,

                "ungrounded":
                    stats.get(
                        "uncited",
                        0,
                    ),
            }
        )

        trace.append(
            step
        )

        # save node decision
        accumulate(
            plan,
            node_id,
            node,
            reply,
        )

        node_id = (
            node["transitions"][
                reply["answer"]
            ]
        )

    # -----------------------------------------------------------------
    # terminal
    # -----------------------------------------------------------------

    if (
        node_id
        not in GRAPH["terminals"]
    ):

        return {
            "case_id":
                case.get(
                    "case_id"
                ),

            "terminal":
                "ROUTING_ERROR",

            "status":
                "error",

            "result": {
                "agent":
                    GRAPH["agent"],

                "status":
                    "error",

                "detail":
                    f"Unknown terminal "
                    f"{node_id!r}",
            },

            "trace":
                trace,
        }

    terminal = (
        GRAPH["terminals"][
            node_id
        ]
    )

    return {
        "case_id":
            case.get(
                "case_id"
            ),

        "terminal":
            node_id,

        "status":
            terminal["status"],

        "result": {
            "agent":
                GRAPH["agent"],

            "status":
                terminal["status"],

            "decision_time":
                checkpoint_context(case)["checkpoint_id"],

            "information_cutoff":
                checkpoint_context(case)["information_cutoff"],

            "output_kind":
                "treatment_recommendation",

            "treatment_plan":
                plan,
        },

        "trace":
            trace,
    }


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------

def load_cases(path):

    data = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(
        data,
        list,
    ):
        raise ValueError(
            "Agent 3 input file must "
            "contain a JSON list."
        )

    return data


def load_env():

    env_path = (
        paths.ROOT / ".env"
    )

    if not env_path.exists():
        return

    for line in (
        env_path
        .read_text(
            encoding="utf-8"
        )
        .splitlines()
    ):

        line = (
            line.strip()
        )

        if (
            not line
            or line.startswith("#")
            or "=" not in line
        ):
            continue

        key, value = (
            line.split(
                "=",
                1,
            )
        )

        os.environ.setdefault(
            key.strip(),
            value.strip(),
        )


def main():

    parser = (
        argparse
        .ArgumentParser()
    )

    parser.add_argument(
        "--infile",
        required=True,
    )

    parser.add_argument(
        "--out",
        default=str(
            paths.DATA
            / "agent3_run.json"
        ),
    )

    parser.add_argument(
        "--model",
        default="claude-sonnet-5-5",
    )

    parser.add_argument(
        "--base-url",
        default=None,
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

    args = (
        parser.parse_args()
    )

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
                "OPENAI_API_KEY not set"
            )

        from openai import (
            OpenAI
        )

        client = (
            OpenAI(
                base_url=
                    args.base_url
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
            result
            .get(
                "result",
                {},
            )
            .get(
                "treatment_plan"
            )
        )

        if plan is None:

            print(
                f"[{case.get('case_id', '?')}]"
                f" -> ABSTAIN"
            )

        else:

            print(
                f"[{case.get('case_id', '?')}]"
            )

            print(
                "  antibiotics:  "
                f"{plan['antimicrobial_timing']['decision']}"
            )

            print(
                "  fluids:       "
                f"{plan['fluids']['decision']}"
            )

            print(
                "  vasopressors: "
                f"{plan['vasopressors']['decision']}"
            )

            print(
                "  MAP target:   "
                f"{plan['map_target']['decision']}"
            )

    meta = {
        "agent":
            GRAPH["agent"],

        "graph_version":
            GRAPH["version"],

        "guideline":
            GRAPH["guideline"],

        "model":
            args.model,

        "dry_run":
            args.dry_run,

        "infile":
            str(infile),

        "n_cases":
            len(cases),

        "sampling": {
            "temperature_requested":
                args.temperature,

            "temperature_accepted":
                CAPS[
                    "temperature"
                ],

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

        "seconds":
            round(
                time.time()
                - start,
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
                "meta":
                    meta,

                "results":
                    results,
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
