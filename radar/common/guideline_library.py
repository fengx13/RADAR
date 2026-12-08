"""Guideline statements from sources other than SSC 2026, in the statement-library format the agents use.

Each agent keeps SSC 2026 (and, for Agent 1, Table 3 and Sepsis-3) as before; these entries are added
next to them so a node scope can name them. Sources are parsed and checked by their knowledge/parse_*.py
script; this module only reads the parsed files.
"""
from __future__ import annotations

import json

from radar.common import paths

KDIGO_AKI = paths.PARSED / "kdigo2012_aki_statements.json"
KDIGO_AKI_TABLE2 = paths.PARSED / "kdigo2012_aki_table2_staging.json"
AHA_ACC = {key: paths.PARSED / f"aha_acc_{key}_recommendations.json"
           for key in ("hf2022", "pe2026", "acs2025", "stroke2026", "ich2022")}
NICE_NG253 = paths.PARSED / "nice_ng253_recommendations.json"
GRADE = {key: paths.PARSED / f"{key}_recommendations.json" for key in ("ats_cap2019", "ats_cap2026", "sccm_steroids2024")}
SOFA2_TABLE2 = paths.PARSED / "sofa2_2025_table2.json"


def _kdigo_strength(grades):
    labels = list(dict.fromkeys(grades))
    if labels == ["Not Graded"]:
        return "KDIGO not graded"
    return "KDIGO grade " + " / ".join("not graded" if g == "Not Graded" else g for g in labels)


def kdigo_aki_statements() -> dict:
    out = {}
    if KDIGO_AKI.exists():
        for row in json.loads(KDIGO_AKI.read_text(encoding="utf-8")):
            if row["lead_in_only"]:
                continue
            out[row["id"]] = {"id": row["id"], "strength": _kdigo_strength(row["grades"]), "certainty": None,
                              "statement": row["statement"], "remarks": [],
                              "source": f"KDIGO 2012 AKI, recommendation {row['number']}"}
    if KDIGO_AKI_TABLE2.exists():
        table = json.loads(KDIGO_AKI_TABLE2.read_text(encoding="utf-8"))
        text = "Table 2 | Staging of AKI. " + " ".join(
            f"Stage {s['stage']}: serum creatinine {s['serum_creatinine']}; urine output {s['urine_output']}."
            for s in table["stages"])
        out[table["id"]] = {"id": table["id"], "strength": "definitional table", "certainty": None,
                            "statement": text, "remarks": [], "source": "KDIGO 2012 AKI, Table 2"}
    return out


def aha_acc_statements() -> dict:
    """AHA/ACC/ASA recommendations (COR/LOE): HF 2022, PE 2026, ACS 2025, stroke 2026, ICH 2022.
    Value statements are left out."""
    out = {}
    for path in AHA_ACC.values():
        if not path.exists():
            continue
        for row in json.loads(path.read_text(encoding="utf-8")):
            if row.get("kind") == "value_statement":
                continue
            out[row["id"]] = {"id": row["id"], "strength": f"COR {row['cor']}, LOE {row['loe']}", "certainty": None,
                              "statement": row["recommendation"], "remarks": [],
                              "source": f"{row['guideline']} guideline, section {row['section'].split(' ')[0]}, "
                                        f"recommendation {row['number']}"}
    return out


def nice_ng253_statements() -> dict:
    """NICE NG253 recommendations; NICE states strength through its wording ('offer' vs 'consider')."""
    out = {}
    if NICE_NG253.exists():
        for row in json.loads(NICE_NG253.read_text(encoding="utf-8")):
            wording = "consider (weaker)" if row["nice_strength_wording"].startswith("consider") else "directive"
            out[row["id"]] = {"id": row["id"], "strength": f"NICE {wording}", "certainty": None,
                              "statement": row["recommendation"], "remarks": [],
                              "source": f"NICE NG253 suspected sepsis, recommendation {row['number']}"}
    return out


def grade_statements() -> dict:
    """GRADE-format guidelines (ATS/IDSA CAP 2019, ATS CAP 2026, SCCM corticosteroids 2024): strength, direction,
    certainty."""
    out = {}
    for path in GRADE.values():
        if not path.exists():
            continue
        for row in json.loads(path.read_text(encoding="utf-8")):
            out[row["id"]] = {"id": row["id"], "strength": f"{row['strength']} {row['direction']}".strip(),
                              "certainty": row.get("certainty"), "statement": row["recommendation"],
                              "remarks": list(row.get("remarks") or []),
                              "source": f"{row['guideline']}, {row['label']}"}
    return out


def sofa2_statements() -> dict:
    """SOFA-2 Table 2 (JAMA 2025) as one definitional entry; footnotes are paraphrased."""
    if not SOFA2_TABLE2.exists():
        return {}
    table = json.loads(SOFA2_TABLE2.read_text(encoding="utf-8"))
    parts = [f"{s['system']}: " + "; ".join(f"{k} = {v}" for k, v in s["points"].items()) + "."
             for s in table["systems"]]
    notes = " ".join(f"({k}) {v}" for k, v in table["footnotes"].items())
    text = "SOFA-2 score, Table 2. " + " ".join(parts) + " Notes: " + notes
    return {table["id"]: {"id": table["id"], "strength": "definitional table", "certainty": None,
                          "statement": text, "remarks": [], "source": "SOFA-2 (JAMA 2025), Table 2"}}


def extra_statements() -> dict:
    """All non-SSC statements, keyed by id. Ids never collide with SSC (stmt_###) or Sepsis-3 ids."""
    return {**kdigo_aki_statements(), **aha_acc_statements(), **nice_ng253_statements(),
            **grade_statements(), **sofa2_statements()}
