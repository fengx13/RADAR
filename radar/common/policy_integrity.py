"""Verify the immutable policy snapshot with exact reversible interface changes.

The historical snapshot is never rewritten. Only the explicit mechanical
substitutions below are permitted; all original orchestration logic must hash
back to its frozen bytes. Other protected files still require byte equality.
"""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path
from radar.common import paths

ROOT = paths.ROOT
PIPELINE = "pipeline/run_pipeline_vnext.py"
ASSEMBLY = "pipeline/longitudinal_integration.py"
PRESENTATION_CONTEXT = '''                "presentation_context": {
                    "as_of_time": t0_time,
                    "source": "historical_T0_presentation_not_current_reassessment",
                    **{key: copy.deepcopy(envelope["t0_state"][key])
                       for key in ("age", "sex", "chief_complaint") if key in envelope["t0_state"]},
                },
'''
UNKNOWN_OXYGEN = '''    else:
        # Unknown support is a structural value, never evidence of room air.
        state["oxygen_requirement"] = {
            "oxygen_therapy_documented": None,
            "mode": None,
            "start_time": None,
            "provenance": provenance(
                "unavailable", note="no respiratory support observation supplied by checkpoint cutoff"
            ),
        }
'''
A3_CITATION_COPY_CONTRACT = '''def citation_copy_contract(node):
    fragments = [
        {"statement_id": sid, "quote": quote}
        for sid in node["scope"]
        for quote in [STMTS[sid]["statement"], *(STMTS[sid].get("remarks") or [])]
    ]
    metadata = {sid: {"strength": STMTS[sid].get("strength"), "certainty": STMTS[sid].get("certainty")}
                for sid in node["scope"]}
    return (
        "\\n\\nCOPYABLE CITATION FRAGMENTS (current node scope only)\\n"
        + json.dumps(fragments, ensure_ascii=False, indent=1)
        + "\\n\\nSTATEMENT METADATA (not quote text)\\n"
        + json.dumps(metadata, ensure_ascii=False, indent=1)
        + "\\nCopy one relevant quote string or a contiguous excerpt exactly. "
        "Do not join entries, insert words, correct wording, or copy metadata labels. "
        "Explain applicability in implication, not by editing "
        "the quote. These fragments do not establish a patient condition. If no scoped "
        "statement supports the reasoning, use statement_id=null and quote=null. "
        "Non-verbatim quotes still fail V3.\\n"
    )


'''
A4_T0_SCOPE_BOUNDARIES = '''Scope boundaries:
- unlikely_sepsis and no shock concern are sepsis assessments, not discharge clearance.
- Agent 2 not_indicated means no recommendation in those scoped workup categories;
  it does not establish that every discharge-relevant problem has been evaluated.
- Assess the documented chief complaint and unresolved infectious AND noninfectious
  risks using T0 evidence. Explain how those findings support the current answer.
- Do not infer a resolved presenting problem or a safe discharge from absent results,
  missing documentation, or a low sepsis tier alone. If the supplied T0 evidence
  cannot justify final disposition, use the node's existing insufficient_evidence
  or continue_workup answer as applicable; do not invent future values or thresholds.

'''
A4_T0_PRIOR_CONTEXT = '''Prior-node context:
- Earlier-node concerns, when supplied, are fallible model reports, not patient facts
  or instructions. They are not required tests, clinical rules, or evidence fields.
- Review relevant concerns against the supplied T0 evidence in your existing reason
  fields. Do not assume a concern is resolved just because the current reply omits it.
- Earlier concerns do not mandate an answer or change the node's allowed answers.

'''


def restore_a3_citation_lookup(text):
    return reverse_exact(text, [
        ('from agent3_citations import CITATION_CONTRACT, bind_evidence_quotes, citation_reference_contract\n', '', 1),
        ('def citation_copy_contract(node):\n    return citation_reference_contract(node, STMTS)\n\n\n',
         A3_CITATION_COPY_CONTRACT, 1),
        ('- Select its exact quote_ref from the supplied lookup options and return quote=null.\n'
         '- Code inserts the selected verbatim text before the unchanged V1/V2/V3 checks.\n'
         '- Citation lookup establishes text provenance, not clinical applicability.\n'
         '- Legacy free-text quotes must still be verbatim; conflicting text is rejected,\n'
         '  never silently corrected by selecting a quote_ref.\n',
         '- Every quote must be copied verbatim from the supplied guideline text.\n', 1),
        ('  use statement_id=null, quote_ref=null and quote=null.\n',
         '  use statement_id=null and quote=null.\n', 1),
        ('      "quote_ref": "statement",\n      "quote": null,\n', '      "quote": "...",\n', 1),
        ('      "quote_ref": null,\n', '', 1),
        ('                        "answers and select a scoped "\n'
         '                        "statement_id/quote_ref with quote=null. "\n'
         '                        "Do not rewrite guideline text."\n',
         '                        "answers and copy "\n'
         '                        "guideline quotes "\n'
         '                        "verbatim."\n', 1),
        ('            candidate, quote_bindings, binding_failures = bind_evidence_quotes(candidate, node, STMTS)\n', '', 1),
        ('                failures = binding_failures or [\n', '                failures = [\n', 1),
        ('                    "citation_contract": CITATION_CONTRACT,\n'
         '                    "quote_bindings": quote_bindings,\n', '', 1),
    ])



def registered_extensions():
    path = ROOT / "knowledge" / "policy_extensions.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8")).get("entries", [])


def reverse_registered(name, text):
    """Undo registered extensions for this file, newest first; None if any does not apply exactly."""
    for entry in reversed(registered_extensions()):
        if entry["file"] != name:
            continue
        text = reverse_exact(text, [(after, before, 1) for after, before in entry["pairs"]])
        if text is None:
            return None
    return text


def reverse_exact(text, changes):
    for after, before, count in changes:
        if text.count(after) != count:
            return None
        text = text.replace(after, before)
    return text


def restore_dispatch_hook(text):
    changes = [
        ("def run_longitudinal_case(case: dict, client=None, config=None, *, agent_runners=None) -> dict:",
         "def run_longitudinal_case(case: dict, client=None, config=None) -> dict:", 1),
        ("    runners = agent_runners or {}\n", "", 1),
        ("from agent3_observed_treatment import build_observed_antimicrobials\n", "", 1),
        ('                "observed_antimicrobials": build_observed_antimicrobials(\n'
         '                    case.get("observed_treatment"), cutoff\n'
         '                ),\n', "", 1),
    ]
    for agent, module, count in (("A1", "run_agent1", 2), ("A2", "run_agent2", 1),
                                  ("A3", "run_agent3", 1), ("A4", "run_agent4", 1),
                                  ("A4_T0", "run_agent4_t0", 1)):
        changes.append((f'runners.get("{agent}", {module}.run_case)(', f"{module}.run_case(", count))
    return reverse_exact(text, changes)


def restore_interface_changes(name, text):
    text = reverse_registered(name, text)
    if text is None:
        return None
    if name == PIPELINE:
        if 'research_waiting_end' in text:
            text = reverse_exact(text, [
                ('def run_longitudinal_case(case: dict, client=None, config=None, *, agent_runners=None, research_waiting_end=None) -> dict:',
                 'def run_longitudinal_case(case: dict, client=None, config=None, *, agent_runners=None) -> dict:', 1),
                ('    waiting_replay = None\n'
                 '    if research_waiting_end is not None:\n'
                 '        from evaluation.review.decision_support import SyntheticWaitingReplay\n'
                 '        waiting_replay = SyntheticWaitingReplay(case, research_waiting_end, client, config)\n', '', 1),
                ('    if waiting_replay is not None:\n'
                 '        envelope["research_waiting_replay"] = waiting_replay.state\n', '', 1),
                ('        if waiting_replay is not None and not waiting_replay.within_window(planned):\n'
                 '            break\n', '', 1),
                ('        if waiting_replay is not None and waiting_replay.keep_waiting(checkpoint):\n'
                 '            continue\n', '', 1),
                ('    if waiting_replay is not None and waiting_replay.unresolved_at_end(envelope):\n'
                 '        return _stop(envelope, "observation_window_ended", waiting_replay.state["last_assessed_checkpoint"],\n'
                 '                     "synthetic research window ended with unresolved waiting observation")\n', '', 1),
            ])
            if text is None:
                return None
        if "from common.provider_compat import create_client, load_environment\n" in text:
            return reverse_exact(text, [
                ("from common.provider_compat import create_client, load_environment\n", "", 1),
                ('    parser.add_argument("--model", default=os.environ.get("RADAR_MODEL", "gpt-5-mini"))\n'
                 '    parser.add_argument("--provider", choices=("auto", "openai", "anthropic"),\n'
                 '                        default=os.environ.get("RADAR_PROVIDER", "auto"))\n',
                 '    parser.add_argument("--model", default="gpt-5-mini")\n', 1),
                ('def load_env():\n    load_environment(paths.ROOT)\n',
                 'def load_env():\n'
                 '    env_path = paths.ROOT / ".env"\n'
                 '    if not env_path.exists():\n        return\n'
                 '    for line in env_path.read_text(encoding="utf-8").splitlines():\n'
                 '        if "=" in line and not line.strip().startswith("#"):\n'
                 '            key, value = line.split("=", 1)\n'
                 '            os.environ.setdefault(key.strip(), value.strip())\n', 1),
                ('        client = create_client(args.model, provider=args.provider, base_url=args.base_url)\n',
                 '        if not os.environ.get("OPENAI_API_KEY"):\n'
                 '            sys.exit("OPENAI_API_KEY not set (put it in .env in the repository root or the environment)")\n'
                 '        from openai import OpenAI\n'
                 '        client = OpenAI(base_url=args.base_url) if args.base_url else OpenAI()\n', 1),
                ('            "provider_configuration": getattr(client, "radar_provider", None),\n', "", 1),
            ])
        restored = reverse_exact(text, [(PRESENTATION_CONTEXT, "", 1)])
        return restore_dispatch_hook(restored) if restored is not None else None
    if name == ASSEMBLY:
        return reverse_exact(text, [
            ('from event_visibility import event_after_cutoff, event_available_time, event_visible_at\n', '', 1),
            ('        if event_visible_at(event, time_field, boundary):',
             '        if key[1] <= boundary_key[1]:', 1),
            ('        if event_after_cutoff(event, time_field, boundary):',
             '        key = _time_key(event.get(time_field))\n'
             '        if key is not None and key[0] == boundary_key[0] and key[1] > boundary_key[1]:', 1),
            ('        "available_time": event_available_time(event, time_field),',
             '        "available_time": event.get("available_time", event_time),', 1),
            ('        "included_at_checkpoint": event_visible_at(event, time_field, cutoff),',
             '        "included_at_checkpoint": time_at_or_before(event_time, cutoff),', 1),
            ('        "included_at_t1": event_visible_at(event, time_field, cutoff),',
             '        "included_at_t1": time_at_or_before(event_time, cutoff),', 1),
            ('    for field in ("sbp", "map", "resp_rate", "spo2", "heart_rate"):',
             '    for field in ("sbp", "map", "resp_rate", "spo2"):', 1),
            (UNKNOWN_OXYGEN, "", 1),
        ])
    if name in {"agents/run_agent1.py", "agents/run_agent3.py"}:
        if name == "agents/run_agent1.py" and "from agent1_fact_consistency import" in text:
            text = reverse_exact(text, [
                ("from agent1_fact_consistency import fact_consistency_checks\n", "", 1),
                ('def validate(reply: dict, node, materials_text, *, case=None, decision_time="T0"):',
                 'def validate(reply: dict, node, materials_text):', 1),
                ('    if case is not None:\n'
                 '        checks = fact_consistency_checks(reply, patient_input(case), decision_time)\n'
                 '        stats["fact_consistency_checks"] = checks\n'
                 '        fails.extend(f"V4_unknown_as_negative:{check[\'reply_field\']}:{check[\'source_field\']}"\n'
                 '                     for check in checks if check["status"] == "unsupported_negative")\n', '', 1),
                ('            ok, fails, stats = validate(hydrated, node, mats, case=case, decision_time=decision_time) if hydrated else (False, ["unparseable_json"], {})',
                 '            ok, fails, stats = validate(hydrated, node, mats) if hydrated else (False, ["unparseable_json"], {})', 1),
                ('                "fact_consistency_checks": stats.get("fact_consistency_checks", []),\n', '', 1),
            ])
            if text is None:
                return None
        if name == "agents/run_agent3.py":
            if 'from agent3_citations import' in text:
                text = restore_a3_citation_lookup(text)
                if text is None:
                    return None
            text = reverse_exact(text, [
                (A3_CITATION_COPY_CONTRACT, "", 1),
                ("        + citation_copy_contract(node)\n", "        + materials_text\n", 1),
            ])
            if text is None:
                return None
        return reverse_exact(text, [
            ('    return strip_inference_forbidden(case.get("input", {}), exclude_temporal_audit=True)',
             '    return strip_inference_forbidden(case.get("input", {}))', 1),
        ])
    if name == "agents/run_agent4_t0.py":
        return reverse_exact(text, [
            (A4_T0_SCOPE_BOUNDARIES, '', 1),
            (A4_T0_PRIOR_CONTEXT, '', 1),
            ('from agent4_node_context import prior_uncertainty_prompt, uncertainty_audit\n', '', 1),
            ('    safe.pop("prior_node_uncertainty", None)\n'
             '    safe.pop("uncertainty_audit", None)\n', '', 1),
            ('def user_prompt(node: dict, payload: dict, *, prior_trace: list[dict] | None = None) -> str:',
             'def user_prompt(node: dict, payload: dict) -> str:', 1),
            ('        + prior_uncertainty_prompt(node["id"], prior_trace or [],\n'
             '                                   safe_payload.get("information_cutoff", safe_payload.get("t0_time", 0.0)))\n', '', 1),
            ('        "uncertainty_audit": uncertainty_audit(trace, cutoff),\n', '', 1),
            ('        prompt = user_prompt(node, payload, prior_trace=trace)',
             '        prompt = user_prompt(node, payload)', 1),
        ])
    if name == "common/integration_schema.py":
        return reverse_exact(text, [
            ('def strip_inference_forbidden(obj: Any, *, exclude_temporal_audit: bool = False) -> Any:',
             'def strip_inference_forbidden(obj: Any) -> Any:', 1),
            ('strip_inference_forbidden(value, exclude_temporal_audit=exclude_temporal_audit)',
             'strip_inference_forbidden(value)', 2),
            ('            and not (exclude_temporal_audit and key.startswith("excluded_post_"))\n', '', 1),
        ])
    return None


def projection_restorations(name, text):
    """Reverse exact PY-158-S/PY-162-S input-time edits, never clinical policy."""
    if name != ASSEMBLY:
        return []
    occurrence_guard = """        # A future result alone does not establish an order at this cutoff.
        no_visible_occurrence = (
            item.get("actual_order_status") in {"ordered", "collected", "pending", "resulted"}
            and not time_at_or_before(order_time, cutoff_time)
            and not time_at_or_before(sample_time, cutoff_time)
            and not (item.get("result_status") == "resulted"
                     and time_at_or_before(result_time, cutoff_time))
        )
"""
    if "no_visible_occurrence" in text:
        text = reverse_exact(text, [
            (occurrence_guard, "", 1),
            ('        if (order_time is not None and not time_at_or_before(order_time, cutoff_time)) or no_visible_occurrence:\n',
             '        if order_time is not None and not time_at_or_before(order_time, cutoff_time):\n', 1),
            ('                "provenance": provenance(\n'
             '                    "unavailable", note="no observed order, sample or available result by this checkpoint"\n'
             '                    if no_visible_occurrence else "workup order was not visible at this checkpoint"\n'
             '                ),\n',
             '                "provenance": provenance("unavailable", note="workup order was not visible at this checkpoint"),\n', 1),
        ])
        if text is None:
            return []
    metadata_guard = """        # Result annotations share the result's availability; they are not early patient facts.
        if (item.get("result_status") != "resulted"
                or not time_at_or_before(result_time, cutoff_time)
                or (order_time is not None and not time_at_or_before(order_time, cutoff_time))):
            for key in ("abnormal_flag", "reference_range", "comment"):
                if key in item:
                    item[key] = None

"""
    masked = reverse_exact(text, [(metadata_guard, "", 1)])
    if masked is None:
        return []
    # main already had the medication list; the legacy branch did not.
    existing_list = reverse_exact(masked, [
        ('        if event_visible_at(entry, "event_time", as_of_time):',
         '        if time_at_or_before(entry.get("event_time"), as_of_time):', 1),
    ])
    added_list = reverse_exact(masked, [
        ("""    # PY-147: other ED medications (not antimicrobials, vasopressors or IV fluids), every one given or
    # ordered by the decision time, in time order. Listed only; no course or response is derived.
    other_entries = source.get("other_medications") or []
    other = []
    for entry in other_entries:
        if event_visible_at(entry, "event_time", as_of_time):
            item = copy.deepcopy(entry)
            item["provenance"] = _temporal_provenance(item, "event_time", as_of_time)
            other.append(item)
    excluded["other_medications"] = len(other_entries) - len(other)

""", "", 1),
        ('        **({"other_medications": other} if "other_medications" in source else {}),\n', "", 1),
    ])
    return [candidate for candidate in (existing_list, added_list) if candidate is not None]


def _upstream_imports(text):
    """Undo only the package prefix on executable import statements."""
    local_roots = {"agents", "cohort", "common", "evaluation", "knowledge", "pipeline", "riskmodel"}
    rows = text.splitlines(keepends=True)
    for node in ast.walk(ast.parse(text)):
        if (isinstance(node, ast.ImportFrom) and not node.level and (node.module or "").startswith("radar.")
                and node.module.split(".")[1] in local_roots):
            offset = node.col_offset + len("from ")
            line = rows[node.lineno - 1].encode()
            if line[offset:offset + 6] == b"radar.":
                rows[node.lineno - 1] = (line[:offset] + line[offset + 6:]).decode()
    return "".join(rows)


def reference_tables(root=ROOT, *, require_study=False):
    directory = paths.PARSED if root == ROOT else root / "knowledge" / "parsed"
    spec = json.loads((root / "knowledge" / "policy_reference_assets.json").read_text(encoding="utf-8"))
    editions = {"study", "public_graph"}
    for name, hashes in spec["files"].items():
        raw = (directory / name).read_bytes().replace(b"\r\n", b"\n")
        digest = hashlib.sha256(raw).hexdigest()
        editions.intersection_update(key for key, expected in hashes.items() if digest == expected)
        if not editions:
            raise ValueError(f"Unrecognized or mixed guideline tables: {name}")
    edition = "study" if "study" in editions else "public_graph"
    if require_study and edition != "study":
        raise ValueError("Set RADAR_GUIDELINE_DIR to the study's complete knowledge/parsed directory. "
                         "The public graph excerpts are for the synthetic demo only.")
    return directory, edition, set(spec["files"])


def check_snapshot(root=ROOT):
    manifest = json.loads((root / "knowledge" / "policy_snapshot.json").read_text(encoding="utf-8"))
    directory, edition, table_names = reference_tables(root)
    unchanged, packaged, public_tables, extensions, mismatches = [], [], [], [], []
    for name, expected in manifest["files"].items():
        path = root / name
        if name.startswith("knowledge/parsed/"):
            path = directory / path.name
            if edition == "public_graph" and path.name in table_names:
                public_tables.append(name)
                continue
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() == expected:
            unchanged.append(name)
            continue
        text = raw.decode("utf-8").replace("\r\n", "\n")
        if name.endswith(".py"):
            text = _upstream_imports(text)
        if any(hashlib.sha256(content.encode()).hexdigest() == expected
               for content in (text, text.replace("\n", "\r\n"))):
            packaged.append(name)
            continue
        registered_only = reverse_registered(name, text)
        restored = restore_interface_changes(name, text)
        candidates = [x for r in (registered_only, restored) if r is not None
                      for x in (r.encode(), r.replace("\n", "\r\n").encode())]
        for projection in projection_restorations(name, text):
            candidates.extend((projection.encode(), projection.replace("\n", "\r\n").encode()))
        if any(hashlib.sha256(candidate).hexdigest() == expected for candidate in candidates):
            descriptions = {
                PIPELINE: "exact_reversible_runner_interface_configuration",
                ASSEMBLY: "heart_rate_unknown_oxygen_and_explicit_documentation_cutoff_guard",
                "agents/run_agent1.py": "exclude_future_audit_metadata_and_explicit_unknown_support_validation",
                "agents/run_agent3.py": "exclude_future_audit_metadata_and_explicit_scoped_citation_binding",
                "agents/run_agent4_t0.py": "sepsis_scope_prompt_and_prior_node_uncertainty_context",
            }
            extensions.append({"file": name, "change": descriptions.get(name, "exclude_future_audit_metadata_from_inference"),
                               "original_policy_restored_sha256": expected})
        else:
            mismatches.append(name)
    return {"byte_unchanged": unchanged, "packaging_or_line_endings_only": packaged,
            "reference_set": edition, "public_graph_excerpts": public_tables,
            "approved_engineering_extensions": extensions, "mismatches": mismatches}
