#!/usr/bin/env python3
"""Agent 1 (recognition) — walk the SSC 2026 decision graph for each Phase 0 case.

Design (mirrors EASY-Triage, with one addition):
  1. control flow      : code + decision graph        — the model has no say
  2. evidence supply   : node-scoped verbatim inject  — no similarity search
  3. clinical judgement: model picks from a closed answer set
  4. expression        : left to a later coordinator; not this script

Three validations run on every model reply:
  V1  answer must be in the node's allowed_answers
  V2  every citation id must be inside the node's scope        (EASY-Triage has this)
  V3  every deterministically hydrated quote must exactly match its frozen source
      and appear verbatim in the injected text                         (EASY-Triage does NOT)

V3 is the addition: in the P4 audit 21.8% of page-cited quotes could not be found in the
text the model had actually been given, while V2 passed 100%.

Usage:
    export OPENAI_API_KEY=...            # or put it in .env next to this file
    python -m agents.run_agent1 --model claude-sonnet-5-5
    python -m agents.run_agent1 --model qwen2.5-32b-instruct --base-url http://localhost:8000/v1
    python -m agents.run_agent1 --dry-run       # no API calls; exercises graph + validators
"""
from __future__ import annotations
import argparse, copy, json, os, pathlib, re, sys, time

from radar.common import output_brevity
from radar.common.prompt_view import prompt_view
from radar.common import parallel
from radar.common import model_usage
from radar.agents.agent1_fact_consistency import fact_consistency_checks
from radar.common.integration_schema import _time_key, strip_inference_forbidden
from radar.agents import agent1_bedside_screen
from radar.common import paths
from radar.common.guideline_library import extra_statements
from radar.common.confidence import check_and_label
from radar.pipeline.event_visibility import event_visible_at

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

HERE = pathlib.Path(__file__).resolve().parent
ROOT = paths.ROOT
GRAPH = json.loads((paths.GRAPH / "agent1_decision_graph.json").read_text(encoding="utf-8"))
STMTS = {s["id"]: s for s in json.loads((paths.PARSED / "ssc2026_statements.json").read_text(encoding="utf-8"))}

# Table 3 is not one of the 129 numbered statements but is quotable, and is the only place
# the possible/probable/definite ladder is operationalised. Expose it as an injectable unit.
_t3 = json.loads((paths.PARSED / "table3_terminology.json").read_text(encoding="utf-8"))
STMTS[_t3["id"]] = {
    "id": _t3["id"], "strength": "definitional table", "certainty": None,
    "statement": _t3["verbatim_intro"] + "  " + "  ".join(
        f'{t["tier"].replace("_", " ").title()}: {t["verbatim"]}' for t in _t3["tiers"]),
    "remarks": [_t3["axis"]],
}
# Sepsis-3 supplies the definitions SSC 2026 assumes but never restates — above all
# what organ dysfunction IS. Without these R2 has no yardstick; see parse_sepsis3.py.
for _u in json.loads((paths.PARSED / "sepsis3_propositions.json").read_text(encoding="utf-8"))["propositions"]:
    STMTS[_u["id"]] = {"id": _u["id"], "strength": _u["strength"], "certainty": None,
                       "statement": _u["statement"], "remarks": _u["remarks"],
                       "source": _u["source"]}

# Non-SSC guidelines (KDIGO 2012 AKI, ...), see common/guideline_library.py.
STMTS.update(extra_statements())

_PHASE0 = paths.DATA / "phase0_cases.json"   # default pilot cases; patient data, outside the repo
CASES = json.loads(_PHASE0.read_text(encoding="utf-8")) if _PHASE0.exists() else []

SYSTEM = """You are one node of a sepsis recognition system in an emergency department.

You are shown (a) a patient as they appear at the moment triage is completed, and
(b) the complete verbatim text of the guideline statements that apply to THIS node.

Rules you must follow exactly:
- Answer ONLY the question for this node. Do not assign an overall sepsis level;
  that is decided elsewhere by code.
- `answer` must be exactly one of the allowed values. Nothing else is accepted.
- When the node requires `leading_alternative`, return it together with `answer`.
  It must be a non-null member of that node's allowed closed set and cannot be omitted.
- For grounded evidence, select the exact `statement_id` shown in the supplied text.
  The system attaches its canonical source quote deterministically; a model-provided
  `quote` is optional and is not trusted as the canonical grounding text.
- If a piece of reasoning has no supporting statement in the supplied text, you may
  still report it, but set `statement_id` and `quote` to null. Do not invent a citation.
- `opposing_evidence` is not optional. List what argues against the answer you gave.
  If nothing does, return an empty list.

CRITICAL — do not confuse "absent" with "not measured":
- A negative answer means the supplied information POSITIVELY SHOWS the thing is not
  there. It does not mean the information is missing.
- If the data needed to decide has not been obtained, the answer is `indeterminate`
  (when that is one of the allowed values), NOT `no`. Put what you would need in
  `missing_information`.
- A guideline statement telling you to ORDER a test is never evidence about that
  test's result. "We suggest measuring lactate" does not support "lactate is normal"
  or "there is no organ dysfunction". Do not cite an ordering statement as evidence
  about a finding.
- Do not treat a normal or unobtainable severity score as ruling the condition out.

Return one JSON object and nothing else:
{
  "answer": "<one of the allowed values>",
  "leading_alternative": "<required allowed value when requested for this node; otherwise omit>",
  "supporting_evidence": [
    {"patient_finding": "...", "statement_id": "stmt_00X", "quote": "optional", "implication": "..."}
  ],
  "opposing_evidence": [
    {"patient_finding": "...", "alternative_explanation": "...", "statement_id": null, "quote": null}
  ],
  "missing_information": ["..."],
  "confidence_pct": <integer 0-100: your probability that an expert clinician reviewing the same information would judge this answer correct>
}"""
SYSTEM += output_brevity.RULE  # PY-181


def materials(node) -> str:
    out = []
    for sid in node["scope"]:
        s = STMTS[sid]
        head = f"[{sid}]  ({s['strength']}"
        head += f", {s['certainty']} certainty" if s["certainty"] else ""
        head += f" — {s['source']}" if s.get("source") else ""
        block = [head + ")", s["statement"]]
        block += [f"Remark: {r}" for r in s["remarks"]]
        out.append("\n".join(block))
    return "\n\n".join(out)


def question_for_time(node, decision_time: str) -> str:
    question = node["question"]
    if decision_time != "T0":
        question = question.replace(
            "Based only on the information available at triage",
            "Based only on the information available by the current reassessment checkpoint",
        ).replace(
            "what is known at triage",
            "what is known by the current reassessment checkpoint",
        )
        if node.get("id") == "R1":
            # PY-176 (ISSUES A1-4): pending cultures are not a reason for indeterminate.
            question += (
                " Judge suspected infection from the presentation, laboratory results and imaging "
                "available by the checkpoint; a culture that has not resulted is not by itself a reason "
                "to answer `indeterminate`. If that information cannot settle the question, "
                "`indeterminate` remains the right answer; do not answer `no` because a culture is pending."
            )
        if node.get("id") == "R2":
            question = (
                "Based only on information available by the current reassessment checkpoint, "
                "is there acute organ dysfunction attributable to the suspected infection? "
                "Use only bedside findings and diagnostic results available by the checkpoint "
                "cutoff. `checkpoint_state.sofa` is computed in code from the components that have "
                "resulted: when `sofa_ge_2_established` is true, SOFA >= 2 is met (components not yet "
                "resulted can only raise the score). Apply sepsis3::baseline_sofa: the baseline SOFA is "
                "zero unless the supplied history or comorbidities show preexisting organ dysfunction "
                "(for example chronic kidney disease, cirrhosis, chronic thrombocytopenia), so a "
                "code-established SOFA >= 2 without such documented preexisting dysfunction is an acute "
                "change; do not require baseline laboratory values that this setting never has. "
                "Attribute that change to the suspected infection unless a documented non-infectious "
                "cause explains it; the competing diagnosis is ranked at R3, not here. Do not infer "
                "unresulted components yourself. Answer `indeterminate` only when the resulted "
                "components and bedside findings cannot settle the question, not because cultures, "
                "imaging or prior values are absent. "
                "Judge each organ system by its worst value since arrival, including the triage vital "
                "signs in `presentation_context.triage_vitals` (SOFA-2 counts the worst points within "
                "24 h); improvement since triage does not remove organ dysfunction already shown."
            )
    return question


def alternative_candidate_ids(node: dict) -> list[str]:
    return [item["id"] for item in node.get("alternative_candidates") or []]


def node_output_contract(node: dict) -> str:
    if not node.get("requires_leading_alternative"):
        return ""
    candidates = alternative_candidate_ids(node)
    example_answer = (
        "alternative_very_unlikely"
        if "alternative_very_unlikely" in node["allowed_answers"]
        else node["allowed_answers"][0]
    )
    example_alternative = (
        "other_noninfectious"
        if "other_noninfectious" in candidates
        else candidates[0]
    )
    example = {
        "answer": example_answer,
        "leading_alternative": example_alternative,
        "supporting_evidence": [],
        "opposing_evidence": [],
        "missing_information": [],
        "confidence_pct": 60,
    }
    return (
        "\n\nREQUIRED CLOSED-SET FIELD FOR THIS NODE\n"
        f"{'=' * 60}\n"
        "Your JSON response MUST include BOTH `answer` and `leading_alternative`, plus "
        "the existing evidence/reasoning fields. `leading_alternative` is REQUIRED: it "
        "cannot be null and cannot be omitted. A null or omitted value will fail "
        "V1 validation. Return it as exactly one candidate id from the list below. "
        "Select a named diagnosis when supported. `other_noninfectious` and "
        "`none_identified` are explicit auditable fallback values, not guideline citations.\n"
        f"allowed leading_alternative values: {candidates}\n"
        "Valid response-shape example (values remain case-dependent):\n"
        f"{json.dumps(example, ensure_ascii=False, indent=2)}"
    )


def patient_input(case) -> dict:
    return strip_inference_forbidden(case.get("input", {}), exclude_temporal_audit=True)


def information_cutoff_for(case, decision_time: str):
    safe = patient_input(case)
    if decision_time != "T0":
        state = safe.get("checkpoint_state") or safe.get("T1_state") or safe
        return state.get("information_cutoff", state.get("as_of_time", decision_time))
    return safe.get("information_cutoff", "T0")


def decision_label_for(case, decision_time: str) -> str:
    if decision_time != "checkpoint":
        return decision_time
    safe = patient_input(case)
    state = safe.get("checkpoint_state") or {}
    checkpoint = safe.get("checkpoint") or {}
    return state.get("checkpoint_id", checkpoint.get("checkpoint_id", "checkpoint"))


def disabled_risk_signal() -> dict:
    return {"enabled": False, "status": "disabled"}


def risk_signal_for_case(case, args) -> dict:
    """The optional ESRP prompt signal was removed on 2026-10-21 (simplification); always disabled."""
    return disabled_risk_signal()


def risk_signal_trace_fields(risk_signal: dict) -> dict:
    if not risk_signal or not risk_signal.get("enabled"):
        return {"risk_signal_used": False}
    return {
        "risk_signal_used": True,
        "risk_signal_name": risk_signal.get("name"),
        "risk_signal_value": risk_signal.get("value"),
        "risk_signal_source": risk_signal.get("source"),
        "risk_signal_decision_time": risk_signal.get("decision_time"),
        "risk_signal_t0_safe": risk_signal.get("t0_safe"),
    }


def system_for_time(decision_time: str) -> str:
    if decision_time == "T0":
        return SYSTEM
    return SYSTEM.replace(
        "as they appear at the moment triage is completed",
        "as reassessed at the current longitudinal checkpoint after new result information becomes available",
    ).replace(
        "at triage",
        "by the current checkpoint cutoff",
    ) + (
        "\n\nREASSESSMENT MODE: Use only information available by the current checkpoint "
        "cutoff. The existing graph topology and frozen scopes are unchanged; do not "
        "invent a new transition or clinical rule."
    )


def bedside_screen_for(node, case, decision_time: str, enabled: bool = True):
    """R2 at T0 only: deterministic comparison of triage vitals against the node's T0 criteria."""
    if not enabled or node.get("id") != "R2" or decision_time != "T0":
        return None
    return agent1_bedside_screen.bedside_screen(patient_input(case))


def user_prompt(node, case, materials_text, decision_time="T0", risk_signal=None,
                bedside_screen=None) -> str:
    label = "PATIENT AT TRIAGE" if decision_time == "T0" else "PATIENT AT CURRENT REASSESSMENT CHECKPOINT"
    question = question_for_time(node, decision_time)
    screen_block = (agent1_bedside_screen.prompt_block(bedside_screen) + "\n\n") if bedside_screen else ""
    return (f"GUIDELINE STATEMENTS AVAILABLE AT THIS NODE\n"
            f"{'=' * 60}\n{materials_text}\n\n"
            f"{label}\n{'=' * 60}\n"
            f"{json.dumps(prompt_view(patient_input(case)), ensure_ascii=False)}\n\n"  # PY-186
            f"{screen_block}"
            f"QUESTION\n{'=' * 60}\n{question}\n"
            f"allowed answers: {node['allowed_answers']}"
            f"{node_output_contract(node)}")


# ----------------------------------------------------------------- validation
def normalise(s: str) -> str:
    """Quote matching must survive smart quotes and whitespace, nothing more."""
    s = (s or "").replace("“", '"').replace("”", '"').replace("’", "'")
    return re.sub(r"\s+", " ", s).strip().lower()


def hydrate_evidence_quotes(reply: dict, node) -> tuple[dict, list[dict]]:
    """Attach exact frozen quotes for explicitly selected, scoped statement IDs."""
    hydrated = copy.deepcopy(reply)
    records = []
    scope = set(node["scope"])
    for field in ("supporting_evidence", "opposing_evidence"):
        for index, evidence in enumerate(hydrated.get(field) or []):
            if not isinstance(evidence, dict):
                continue
            statement_id = evidence.get("statement_id")
            if statement_id is None or statement_id not in scope:
                continue
            source = STMTS.get(statement_id)
            canonical_quote = source.get("statement") if isinstance(source, dict) else None
            if not isinstance(canonical_quote, str) or not canonical_quote:
                continue
            model_quote = evidence.get("quote")
            evidence["quote"] = canonical_quote
            evidence["quote_source"] = "deterministic_statement_lookup"
            evidence["quote_hydrated"] = True
            records.append({
                "evidence_field": field,
                "evidence_index": index,
                "statement_id": statement_id,
                "model_quote": model_quote,
                "quote_source": "deterministic_statement_lookup",
            })
    return hydrated, records


def validate(reply: dict, node, materials_text, *, case=None, decision_time="T0"):
    """Return (ok, [failure codes], stats)."""
    fails, stats = [], {"cited": 0, "uncited": 0}
    if not isinstance(reply, dict):
        return False, ["not_an_object"], stats
    if reply.get("answer") not in node["allowed_answers"]:
        fails.append(f"V1_answer_not_allowed:{reply.get('answer')!r}")
    fails += check_and_label(reply)
    if node.get("requires_leading_alternative"):
        leading = reply.get("leading_alternative")
        allowed_alternatives = alternative_candidate_ids(node)
        if leading not in allowed_alternatives:
            fails.append(f"V1_leading_alternative_not_allowed:{leading!r}")

    scope = set(node["scope"])
    for field in ("supporting_evidence", "opposing_evidence"):
        for ev in reply.get(field) or []:
            sid, quote = ev.get("statement_id"), ev.get("quote")
            if sid is None and quote is None:
                stats["uncited"] += 1
                continue
            stats["cited"] += 1
            if sid not in scope:
                fails.append(f"V2_out_of_scope:{field}:{sid}")
                continue
            source = STMTS.get(sid)
            if not isinstance(source, dict):
                fails.append(f"V2_statement_unresolved:{field}:{sid}")
                continue
            canonical_quote = source.get("statement")
            if not isinstance(canonical_quote, str) or not canonical_quote:
                fails.append(f"V3_canonical_source_missing:{field}:{sid}")
                continue
            if quote != canonical_quote or canonical_quote not in materials_text:
                fails.append(f"V3_quote_not_verbatim:{field}:{sid}")
    if case is not None:
        checks = fact_consistency_checks(reply, patient_input(case), decision_time)
        stats["fact_consistency_checks"] = checks
        fails.extend(f"V4_unknown_as_negative:{check['reply_field']}:{check['source_field']}"
                     for check in checks if check["status"] == "unsupported_negative")
    return not fails, fails, stats


# ----------------------------------------------------------------- model call
# Reasoning models (gpt-5*, o*) reject temperature and fix it at 1. We still want the
# most reproducible setting each model will accept, and we want the paper to state
# honestly which knobs were actually honoured — so negotiate once and record the result.
CAPS = {"temperature": True, "seed": True}
FINGERPRINTS = set()
MODEL_SNAPSHOTS = set()


def call_model(client, model, system, user, temperature, seed):
    kw = {"model": model, "response_format": {"type": "json_object"},
          "messages": [{"role": "system", "content": system},
                       {"role": "user", "content": user}], **model_usage.request_options()}
    if temperature is not None and CAPS["temperature"]: kw["temperature"] = temperature
    if seed is not None and CAPS["seed"]:               kw["seed"] = seed
    while True:
        try:
            r = client.chat.completions.create(**kw)
            break
        except Exception as e:
            dropped = model_usage.drop_rejected(kw, e)
            if dropped is None:
                raise
            if dropped in CAPS:
                CAPS[dropped] = False
            print(f"   [note] {model} 不接受 {dropped}，已去掉该参数继续"
                  f"{'（本次运行不再是确定性的，meta 会记录）' if dropped == 'temperature' else ''}")
    fp = getattr(r, "system_fingerprint", None)
    if fp: FINGERPRINTS.add(fp)
    returned_model = getattr(r, "model", None)
    if returned_model: MODEL_SNAPSHOTS.add(returned_model)
    model_usage.record(sys.modules[__name__], r)
    return r.choices[0].message.content, r.usage.total_tokens if r.usage else None


def parse_json(text):
    try:
        return json.loads(text)
    except Exception:
        m = re.search(r"\{.*\}", text or "", re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except Exception:
                pass
    return None


def stub(node, case):
    """Offline stand-in so the graph and validators can be exercised without an API."""
    mock_answers = case.get("mock_agent1_answers") or {}
    if node["id"] in mock_answers:
        mock = mock_answers[node["id"]]
        ans = mock.get("answer") if isinstance(mock, dict) else mock
        ans = ans if ans in node["allowed_answers"] else node["allowed_answers"][0]
        sid = node["scope"][0]
        reply = {
            "answer": ans,
            "supporting_evidence": [{
                "patient_finding": "synthetic reassessment fixture",
                "statement_id": sid,
                "quote": STMTS[sid]["statement"],
                "implication": "engineering dry-run answer",
            }],
            "opposing_evidence": [],
            "missing_information": [],
            "confidence_pct": 50,
        }
        if node.get("requires_leading_alternative"):
            requested = mock.get("leading_alternative") if isinstance(mock, dict) else None
            reply["leading_alternative"] = (
                requested if requested in alternative_candidate_ids(node) else "none_identified"
            )
        return json.dumps(reply)
    # Dry-run stub only. At a checkpoint the input carries checkpoint_state and
    # presentation_context instead of the triage snapshot; tolerate both.
    v = (case["input"].get("triage_vitals")
         or (case["input"].get("checkpoint_state") or {}).get("vitals") or {})
    v = {k: v.get(k) for k in ("resp_rate", "sbp")}
    cc = (case["input"].get("chief_complaint")
          or (case["input"].get("presentation_context") or {}).get("chief_complaint") or "").lower()
    infected = any(k in cc for k in ("fever", "ili", "wound", "infect", "cough", "uti"))
    ans = {"R1":  "yes" if infected else "no",
           "R2":  "yes" if (v["resp_rate"] or 0) >= 22 or (v["sbp"] or 999) <= 100 else "no",
           "R3a": "alternative_less_likely" if infected else "alternative_also_likely",
           "R3b": "alternative_also_likely",
           "R4":  "yes" if (v["sbp"] or 999) <= 100 else "no"}[node["id"]]
    ans = ans if ans in node["allowed_answers"] else node["allowed_answers"][0]
    sid = node["scope"][0]
    reply = {
        "answer": ans,
        "supporting_evidence": [{"patient_finding": "stub", "statement_id": sid,
                                 "quote": STMTS[sid]["statement"], "implication": "stub"}],
        "opposing_evidence": [], "missing_information": ["laboratory results"],
        "confidence_pct": 50}
    if node.get("requires_leading_alternative"):
        reply["leading_alternative"] = "none_identified" if infected else "other_noninfectious"
    return json.dumps(reply)


# ----------------------------------------------------------------- graph walk
def r2_code_decision(node, case, decision_time):
    """PY-169 (ISSUES A1-1): at a reassessment checkpoint, R2 is answered in code when the SOFA
    components that have resulted already total >= 2 (computed in pipeline.longitudinal_integration;
    unresulted components can only raise the total). Otherwise the model answers R2 as before."""
    if node.get("id") != "R2" or decision_time == "T0":
        return None
    state = (case.get("input") or {}).get("checkpoint_state") or {}
    sofa = state.get("sofa") if isinstance(state, dict) else None
    if not isinstance(sofa, dict) or sofa.get("sofa_ge_2_established") is not True:
        return None
    sid = "sepsis3::organ_dysfunction_criterion"
    scored = {k: v for k, v in (sofa.get("subscores") or {}).items() if v is not None}
    return {
        "answer": "yes",
        "supporting_evidence": [{
            "patient_finding": ("SOFA from the results available at this checkpoint: "
                                + ", ".join(f"{k} {v}" for k, v in scored.items())
                                + f"; total {sofa.get('total_from_available_components')}"),
            "statement_id": sid, "quote": STMTS[sid]["statement"],
            "implication": "SOFA >= 2 from resulted components establishes organ dysfunction (code rule)."}],
        "opposing_evidence": [],
        "missing_information": ["baseline SOFA (chronic organ dysfunction cannot be excluded)"]
                               + [f"{c} not resulted" for c in sofa.get("components_missing") or []],
        "decided_by": "code_sofa_ge_2",
    }


def current_map(case, decision_time):
    """Latest mean arterial pressure visible at this decision time (triage at T0, else checkpoint vitals)."""
    inp = case.get("input") or {}
    if decision_time == "T0":
        tv = (inp.get("triage_vitals") or {})
        if isinstance(tv.get("map"), (int, float)):
            return float(tv["map"])
        sbp, dbp = tv.get("sbp"), tv.get("dbp")
        return (sbp + 2 * dbp) / 3 if isinstance(sbp, (int, float)) and isinstance(dbp, (int, float)) else None
    vit = ((inp.get("checkpoint_state") or {}).get("vitals") or {})
    return float(vit["map"]) if isinstance(vit.get("map"), (int, float)) else None


def r4_code_decision(node, case, decision_time):
    """PY-195 (Yana, 2026-10-26): MAP < 65 mm Hg at the decision time answers R4 "yes" in code
    (Sepsis-3 septic shock criteria and SSC MAP target 65; both in the node scope). Otherwise the
    model answers R4 as before. R3 still weighs a non-infectious cause of the hypotension.
    PY-207 (Yana, 2026-11-10, after clinician review by Dave and Mike): one MAP < 65 is "possible,
    need more data" (a single automated reading may be a measurement error, a wrong cuff size or a
    low baseline). It is confirmed by a second MAP < 65 or by a resulted lactate >= 2 mmol/L. The
    answer stays "yes" so the tier logic is unchanged; the confirmation is reported separately."""
    if node.get("id") != "R4":
        return None
    m = current_map(case, decision_time)
    if m is None or m >= 65:
        return None
    confirmation = shock_confirmation(case, decision_time)
    sid, sid2 = "sepsis3::septic_shock_criteria", "stmt_013"
    missing = (["repeat blood pressure with a correctly sized cuff", "lactate"]
               if confirmation == "unconfirmed_single_reading" else [])
    return {
        "answer": "yes",
        "supporting_evidence": [
            {"patient_finding": f"MAP {m:.0f} mm Hg at {decision_time}", "statement_id": sid,
             "quote": STMTS[sid]["statement"], "implication": "Hypotension below MAP 65: shock concern (code rule)."},
            {"patient_finding": f"MAP {m:.0f} mm Hg", "statement_id": sid2, "quote": STMTS[sid2]["statement"],
             "implication": "Below the SSC initial MAP target of 65 mm Hg."}],
        "opposing_evidence": ([{"patient_finding": "single blood-pressure reading; not yet repeated",
                                "statement_id": None, "quote": None,
                                "implication": "May be a measurement error, a wrong cuff size or a low baseline."}]
                              if confirmation == "unconfirmed_single_reading" else []),
        "missing_information": missing + ["response to fluid resuscitation", "repeat lactate"],
        "decided_by": "code_map_below_65" if confirmation != "unconfirmed_single_reading"
                      else "code_map_below_65_unconfirmed",
        "shock_confirmation": confirmation,
    }


def shock_confirmation(case, decision_time):
    """PY-207: how a MAP < 65 at this decision time is supported.
    A repeat requires a distinct, earlier MAP measurement visible at this cutoff.
    The existing lactate evidence and thresholds are unchanged."""
    if decision_time == "T0":
        return "unconfirmed_single_reading"
    inp = case.get("input") or {}
    state = inp.get("checkpoint_state") or {}
    trend = state.get("vitals_trend")
    item = trend.get("map") if isinstance(trend, dict) else None
    item = item if isinstance(item, dict) else {}
    latest = (state.get("vitals_metadata") or {}).get("map", {"measurement_time": item.get("latest_time")})
    cutoff = information_cutoff_for(case, decision_time)
    if isinstance(latest, dict) and event_visible_at(latest, "measurement_time", cutoff):
        latest_key = _time_key(latest["measurement_time"])

        def is_earlier_measurement(observation):
            return (event_visible_at(observation, "measurement_time", cutoff)
                    and _time_key(observation["measurement_time"])[1] < latest_key[1])

        previous = item.get("previous")
        if ((item.get("n") or 0) >= 2 and isinstance(previous, (int, float)) and previous < 65
                and _time_key(item.get("latest_time")) == latest_key
                and item.get("latest") == (state.get("vitals") or {}).get("map")
                and is_earlier_measurement({"measurement_time": item.get("previous_time")})):
            return "confirmed_repeat_map"

        context = inp.get("presentation_context") or {}
        tv = inp.get("triage_vitals") or context.get("triage_vitals") or {}
        triage_time = (inp.get("t0_time", case.get("t0_time")) if inp.get("triage_vitals")
                       else context.get("as_of_time"))
        triage = {"measurement_time": triage_time, **tv}
        tmap, sbp, dbp = tv.get("map"), tv.get("sbp"), tv.get("dbp")
        if not isinstance(tmap, (int, float)) and isinstance(sbp, (int, float)) and isinstance(dbp, (int, float)):
            tmap = (sbp + 2 * dbp) / 3
        if isinstance(tmap, (int, float)) and tmap < 65 and is_earlier_measurement(triage):
            return "confirmed_repeat_map"
    labs = state.get("labs") if isinstance(state, dict) else None
    for key in ("lactate_repeat", "lactate_initial"):
        lab = labs.get(key) if isinstance(labs, dict) else None
        if isinstance(lab, dict) and isinstance(lab.get("value"), (int, float)) and lab["value"] >= 2:
            return "confirmed_lactate"
    return "unconfirmed_single_reading"


def run_case(case, client, args):
    decision_time = getattr(args, "decision_time", "T0")
    decision_label = decision_label_for(case, decision_time)
    information_cutoff = information_cutoff_for(case, decision_time)
    risk_signal = risk_signal_for_case(case, args)
    trace, node_id, guard, answers_so_far = [], GRAPH["entry"], 0, {}
    while node_id in GRAPH["nodes"] and guard < 12:
        guard += 1
        node = dict(GRAPH["nodes"][node_id], id=node_id)
        mats = materials(node)
        screen = bedside_screen_for(node, case, decision_time, True)   # always on (2026-10-21 simplification)
        up = user_prompt(node, case, mats, decision_time, risk_signal, screen)

        reply, fails, attempts, tokens = None, ["no_attempt"], [], 0
        code_reply, stats = (r2_code_decision(node, case, decision_time)
                             or r4_code_decision(node, case, decision_time)), {}   # PY-195
        if code_reply is not None:
            reply, fails = code_reply, []
            attempts.append({"attempt": 0, "ok": True, "failures": [], "raw": None,
                             "source": code_reply["decided_by"]})
        for attempt in range(2):                      # one repair retry, then abstain
            if code_reply is not None:                # PY-169/195: R2/R4 answered in code, no model call
                break
            base_system = system_for_time(decision_time)
            sys_prompt = base_system if attempt == 0 else base_system + (
                "\n\nYour previous reply was rejected: " + "; ".join(fails) +
                "\nSelect only statement ids that appear in the supplied statements; "
                "the system will attach their canonical quotes deterministically. Satisfy every required "
                "closed-set field for this node.")
            raw, tok = (stub(node, case), 0) if args.dry_run else \
                       call_model(client, args.model, sys_prompt, up,
                                  args.temperature, args.seed)
            tokens += tok or 0
            cand = parse_json(raw)
            hydrated, quote_hydrations = hydrate_evidence_quotes(cand, node) if cand else (None, [])
            ok, fails, stats = validate(hydrated, node, mats, case=case, decision_time=decision_time) if hydrated else (False, ["unparseable_json"], {})
            attempts.append({
                "attempt": attempt,
                "ok": ok,
                "failures": fails,
                "raw": raw,
                "quote_hydrations": quote_hydrations,
                "fact_consistency_checks": stats.get("fact_consistency_checks", []),
            })
            if ok:
                reply = hydrated
                break

        step = {"node": node_id, "title": node["title"],
                "question": question_for_time(node, decision_time),
                "allowed_answers": node["allowed_answers"],
                "decision_time": decision_label,
                "information_cutoff": information_cutoff,
                "graph_version": GRAPH["version"],
                "scope": node["scope"], "attempts": attempts, "tokens": tokens}
        step.update(risk_signal_trace_fields(risk_signal))
        if screen is not None:
            step["bedside_screen"] = screen
        if reply is None:
            step["outcome"] = "abstained"
            trace.append(step)
            abstain = dict(GRAPH["abstain"])
            abstain["graph_version"] = GRAPH["version"]
            return {"case_id": case["case_id"], "result": abstain,
                    "risk_signal": risk_signal, "trace": trace}
        step.update(answer=reply["answer"], reply=reply, ungrounded=stats.get("uncited", 0))
        if reply.get("decided_by"):
            step["decided_by"] = reply["decided_by"]
        if node.get("requires_leading_alternative"):
            leading = reply["leading_alternative"]
            step["leading_alternative"] = leading
            step["leading_alternative_specific"] = leading not in {
                "other_noninfectious", "none_identified"
            }
        trace.append(step)
        answers_so_far[node_id] = reply["answer"]
        nxt = node["transitions"][reply["answer"]]
        if isinstance(nxt, dict):                       # terminal = f(this answer, an earlier one)
            key = next((f"{n}:{answers_so_far[n]}" for n in nxt["depends_on"]
                        if n in answers_so_far), None)
            nxt = nxt["map"].get(key)
            if nxt is None:
                step["outcome"] = "routing_error"
                return {"case_id": case["case_id"], "terminal": "ROUTING_ERROR",
                        "result": {"tier": "error", "detail": f"no transition for {key!r}",
                                   "graph_version": GRAPH["version"]},
                        "trace": trace}
        node_id = nxt

    terminal = dict(GRAPH["terminals"].get(node_id, {"tier": "error"}))
    r4_step = next((st for st in trace if st.get("node") == "R4" and st.get("answer") == "yes"), None)
    if r4_step is not None:                              # PY-207: shock confirmation reported with the tier
        terminal["shock_confirmation"] = (r4_step.get("reply") or {}).get("shock_confirmation", "model")
    terminal["decision_time"] = decision_label
    terminal["information_cutoff"] = information_cutoff
    terminal["mode"] = "recognition" if decision_time == "T0" else "reassessment"
    # Which of Table 3's three information sources this tier actually rests on.
    # Table 3 words every tier as "history, clinical examination, and diagnostic
    # testing". At T0 the third does not exist, so a T0 tier — definite most of
    # all — is a pre-test judgement and must be reported separately from a
    # checkpoint one. E1 is scored as two groups on exactly this split.
    terminal["evidence_basis"] = "pre_test" if decision_time == "T0" else "post_test"
    if decision_time != "T0":
        terminal["graph_limitations"] = [
            "The v0.7 topology is shared by T0 and checkpoint reassessment; the two "
            "differ in what R2 and R3 may be answered on, not in their transitions.",
        ]
    terminal["graph_version"] = GRAPH["version"]
    if getattr(args, "p_sepsis", False):
        terminal["p_sepsis"], step_p = estimate_p_sepsis(case, trace, terminal, client, args, decision_time)
        trace.append(step_p)
    return {"case_id": case["case_id"], "terminal": node_id,
            "result": terminal, "risk_signal": risk_signal, "trace": trace}


P_SEPSIS_QUESTION = (
    "Using only the patient information above and the answers already given at each node, estimate the "
    "probability that this patient has sepsis by Sepsis-3 criteria (suspected infection with acute organ "
    "dysfunction attributable to it). This number is recorded for calibration analysis; it does not change "
    "the tier. Reply with JSON only: {\"p_sepsis\": <number between 0 and 1>}"
)


def estimate_p_sepsis(case, trace, terminal, client, args, decision_time):
    """One extra call after the tier is fixed: a numeric probability for calibration (ECE, Brier).
    Invalid or missing replies are recorded as None; the tier is never changed."""
    answers = [{"node": s["node"], "answer": s.get("answer")} for s in trace if s.get("answer") is not None]
    label = "PATIENT AT TRIAGE" if decision_time == "T0" else "PATIENT AT CURRENT REASSESSMENT CHECKPOINT"
    user = (f"{label}\n{'=' * 60}\n{json.dumps(patient_input(case), ensure_ascii=False)}\n\n"
            f"NODE ANSWERS\n{'=' * 60}\n{json.dumps(answers)}\nassigned tier: {terminal.get('tier')}\n\n"
            f"QUESTION\n{'=' * 60}\n{P_SEPSIS_QUESTION}")
    if args.dry_run:
        raw, tok = json.dumps({"p_sepsis": {"unlikely_sepsis": 0.05, "possible_sepsis": 0.3,
                                            "probable_sepsis": 0.7, "definite_sepsis": 0.9}.get(terminal.get("tier"), 0.5)}), 0
    else:
        raw, tok = call_model(client, args.model, system_for_time(decision_time), user, args.temperature, args.seed)
    reply = parse_json(raw) or {}
    p = reply.get("p_sepsis")
    p = float(p) if isinstance(p, (int, float)) and 0 <= p <= 1 else None
    return p, {"node": "P_SEPSIS", "title": "calibration probability (does not change the tier)",
               "attempts": [{"attempt": 0, "ok": p is not None, "raw": raw}], "tokens": tok or 0, "p_sepsis": p}


def load_cases(path):
    data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and "cases" in data:
        return data["cases"]
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return [data]
    raise ValueError("Agent 1 input must be a case object, list, or {'cases': [...]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="claude-sonnet-5-5")
    ap.add_argument("--base-url", default=None, help="set for vLLM / local servers")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="dropped automatically if the model refuses it (gpt-5*, o*)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--repeats", type=int, default=1,
                    help="rerun every case N times; reports how often the tier changes")
    ap.add_argument("--dry-run", action="store_true")
    parallel.add_workers_argument(ap)
    ap.add_argument("--decision-time", choices=("T0", "T1", "checkpoint"), default="T0",
                    help="T1 is a legacy reassessment label; checkpoint uses the supplied checkpoint id")
    ap.add_argument("--infile", default=None,
                    help="optional case JSON; defaults to the frozen Phase-0 cases")
    ap.add_argument("--preview-prompts", action="store_true",
                    help="print prompt previews without calling a model or writing results")
    ap.add_argument("--preview-case-id", default=None,
                    help="limit --preview-prompts to one case_id")
    ap.add_argument("--out", default=str(paths.DATA / "phase0_agent1_run.json"))
    args = ap.parse_args()

    cases = load_cases(args.infile) if args.infile else CASES
    if args.preview_prompts:
        shown = 0
        for case in cases:
            if args.preview_case_id and case.get("case_id") != args.preview_case_id:
                continue
            risk_signal = risk_signal_for_case(case, args)
            node_id = GRAPH["entry"]
            node = dict(GRAPH["nodes"][node_id], id=node_id)
            print(f"--- PROMPT PREVIEW {case.get('case_id')} {node_id} ---")
            print(user_prompt(node, case, materials(node), args.decision_time, risk_signal,
                              bedside_screen_for(node, case, args.decision_time,
                                                 True)))
            shown += 1
        if shown == 0:
            raise SystemExit("no cases matched --preview-case-id")
        return

    client = None
    if not args.dry_run:
        env = paths.ROOT / ".env"
        if env.exists():
            for line in env.read_text(encoding="utf-8").splitlines():
                if "=" in line and not line.strip().startswith("#"):
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())
        if not os.environ.get("OPENAI_API_KEY"):
            sys.exit("OPENAI_API_KEY not set (put it in .env in the repository root)")
        from openai import OpenAI
        client = OpenAI(base_url=args.base_url) if args.base_url else OpenAI()

    t0, results, repeat_tiers = time.time(), [], {}

    def all_repeats(case):
        """Every repeat of one case, kept together so ordering stays stable."""
        out = []
        for rep in range(max(1, args.repeats)):
            r = run_case(case, client, args)
            if "truth" in case:
                r["truth"] = case["truth"]
            if "label" in case:
                r["label"] = case["label"]
            r["repeat"] = rep                 # repeat 0 is the run everything else scores
            out.append(r)
        return out

    per_case = parallel.run_cases(
        cases, all_repeats, workers=getattr(args, "workers", 1),
        label=lambda c: c.get("case_id"), progress=False)

    for case, group in zip(cases, per_case):
        if isinstance(group, dict):           # a runner_error came back, not a list
            results.append(group)
            print(f"[{case['case_id']}] {group.get('error', 'runner error')}")
            continue
        results.extend(group)
        tiers = [r["result"].get("tier", "?") for r in group]
        repeat_tiers[case["case_id"]] = tiers
        shown = tiers[0] + ("" if len(set(tiers)) == 1 else f"  ⚠ 重复间不一致 {tiers}")
        label = case.get("label", "")[:26]
        truth_text = f" (truth sep3={case['truth'].get('sep3')})" if "truth" in case else ""
        print(f"[{case['case_id']}] {label:<28} -> {shown:<14}{truth_text}")

    if args.repeats > 1:
        unstable = [c for c, t in repeat_tiers.items() if len(set(t)) > 1]
        print(f"\n  稳定性：{args.repeats} 次重复中档位发生变化的病例 "
              f"{len(unstable)}/{len(cases)}   {unstable or '无'}")

    meta = {"model": args.model, "dry_run": args.dry_run,
            "sampling": {
                "temperature_requested": args.temperature,
                "temperature_accepted": CAPS["temperature"],
                "seed_requested": args.seed,
                "seed_accepted": CAPS["seed"],
                "effective": ("deterministic" if args.dry_run or CAPS["temperature"]
                              else "model default (temperature fixed at 1) — "
                                   "run-to-run variation expected"),
                "model_snapshots": sorted(MODEL_SNAPSHOTS),
                "system_fingerprints": sorted(FINGERPRINTS)},
            "graph_version": GRAPH["version"], "guideline": GRAPH["guideline"],
            "decision_time": args.decision_time,
            "mode": "recognition" if args.decision_time == "T0" else "reassessment",
            "risk_signal": {"mode": "none", "enabled": False},
            "n_statements_in_library": len(STMTS), "repeats": args.repeats,
            "repeat_tiers": repeat_tiers, "seconds": round(time.time() - t0, 1)}
    if not args.dry_run and not CAPS["temperature"]:
        print("\n  ⚠ 该模型不允许 temperature=0，本次结果不可逐字复现。"
              "\n    要报告稳定性，跑 --repeats 3 看档位有没有跳。")
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "results": results}, f, ensure_ascii=False, indent=1)
    print(f"\n-> {args.out}   ({meta['seconds']}s)")


if __name__ == "__main__":
    main()
