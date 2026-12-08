"""Where RADAR finds its knowledge files, patient inputs and outputs.

Patient-level data never live in this repository. Three locations are
configurable through environment variables:

    RADAR_DATA    patient inputs (default: RADAR_input in the working directory),
                  organised by database: MIMIC/ and Stanford/
    RADAR_OUTPUT  run outputs (default: RADAR_output in the working directory)
    RADAR_RAW     the lab Data/ folder: 1_raw/ (source databases) and 2_master/data/ (master tables)
                  (default: Data in the working directory)

``DATA / name`` resolves a file name the way the original flat 04_Data
folder did, so the code can keep writing ``D / "cohort100_cases.json"``:

* cohort inputs (cases, case ids, identifiers, meta, longitudinal inputs,
  states, caches) go to RADAR_DATA/MIMIC or RADAR_DATA/Stanford;
* synthetic test fixtures shipped in tests/fixtures are found there;
* everything else (runs, scores, evaluations) goes to RADAR_OUTPUT.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from radar.common.provider_compat import load_environment

load_environment()

ROOT = Path(__file__).resolve().parent.parent   # installed package resources
KNOWLEDGE = ROOT / "knowledge"
PARSED = Path(os.environ.get("RADAR_GUIDELINE_DIR") or KNOWLEDGE / "parsed").expanduser().resolve()
GRAPH = KNOWLEDGE / "graph"
SOURCES = KNOWLEDGE / "sources"          # guideline PDFs, local only (git-ignored)
REFERENCES = Path(os.environ.get("RADAR_REFERENCES", ROOT / "references")).expanduser()
FIXTURES = ROOT / "tests" / "fixtures"

INPUT_ROOT = Path(os.environ.get("RADAR_DATA", Path.cwd() / "RADAR_input")).expanduser()
# Inputs are versioned by extraction: RADAR_input/in_<date>/{MIMIC,Stanford}. The version comes from
# RADAR_INPUT_VERSION, else from the one-line file RADAR_input/CURRENT, else the root itself (old layout).
_version = os.environ.get("RADAR_INPUT_VERSION") or (
    (INPUT_ROOT / "CURRENT").read_text(encoding="utf-8").strip() if (INPUT_ROOT / "CURRENT").exists() else "")
INPUT_DIR = INPUT_ROOT / _version if _version else INPUT_ROOT
OUTPUT_DIR = Path(os.environ.get("RADAR_OUTPUT", Path.cwd() / "RADAR_output")).expanduser()
RAW_ROOT = Path(os.environ.get("RADAR_RAW", Path.cwd() / "Data")).expanduser()
MIMIC_RAW = RAW_ROOT / "1_raw" / "mimic"                       # mimic-iv-3.1/, mimic-iv-ed-2.2/, mimic-iv-note-2.2/, mimic-iv-ecg-1.0/
MCMED_RAW = RAW_ROOT / "1_raw" / "stanford" / "mc-med-1.0.0"   # MC-MED files, gzip-compressed
MASTER = RAW_ROOT / "2_master" / "data"                        # mimic/master_data.csv.gz, stanford/stanford_data.csv.gz
LAB_DEFINITIONS = RAW_ROOT / "2_master" / "code" / "definitions" / "src"
# Treatment timing per MIMIC encounter, built by DART (earlier Sepsis-3 definition)
SEPSIS_ANALYSIS = ROOT.parent.parent / "DART" / "0_data" / "data" / "sepsis_tables" / "mimic" / "sepsis_analysis.csv.gz"

# Cohort size used by the cohort/ build scripts (RADAR_COHORT_N, default 100): file stems
# cohort<N>_ (MIMIC-IV-ED) and stanford<N>_ (MC-MED), e.g. RADAR_COHORT_N=1500 -> cohort1500_*.
COHORT_N = os.environ.get("RADAR_COHORT_N", "100").strip() or "100"
if not COHORT_N.isdigit():
    raise ValueError(f"RADAR_COHORT_N must be a whole number, got {COHORT_N!r}")
MIMIC_STEM = f"cohort{COHORT_N}"
MCMED_STEM = f"stanford{COHORT_N}"

_SITE_RE = ((re.compile(r"^(_cache_)?(cohort\d+|phase0)_"), "MIMIC"),
            (re.compile(r"^(_cache_)?stanford\d+_"), "Stanford"))
_INPUT = re.compile(r"(^_cache_|_cases(_meta|_retired)?\.json$|_case_ids\.json$|_identifiers(_retired)?\.json$"
                    r"|_longitudinal_cases(_v\d+)?\.json$|_t1_states\.json$|_tsofa_states\.json$)")


def _site(name: str) -> str | None:
    for pattern, site in _SITE_RE:
        if pattern.match(name):
            return site
    return None


class _DataDir:
    """``DATA / "file.json"`` -> the Path that file has in the split layout."""

    def __truediv__(self, name) -> Path:
        name = str(name)
        site = _site(name)
        if site and _INPUT.search(name):
            return INPUT_DIR / site / name
        fixture = FIXTURES / name
        if fixture.exists():
            return fixture
        if not (OUTPUT_DIR / name).exists():
            # runs live one folder each (RADAR_output/r<date>_<input>_<model>_<tag>/); find the file by name
            hits = sorted(p for p in OUTPUT_DIR.glob(f"r*/{name}")) or sorted(OUTPUT_DIR.glob(f"r*/*/{name}"))
            if hits:
                return hits[-1]
        return OUTPUT_DIR / name

    def __fspath__(self) -> str:
        return str(OUTPUT_DIR)

    __str__ = __fspath__

    def __repr__(self) -> str:
        return f"DataDir(input={INPUT_DIR}, output={OUTPUT_DIR})"


DATA = _DataDir()


CODE_DIRS = ("cohort", "knowledge", "agents", "pipeline", "evaluation", "common")


def code_files(pattern="*.py"):
    """Every source file of the step packages (what the flat 03_Agent folder used to hold)."""
    out = []
    for d in CODE_DIRS:
        out.extend(sorted((ROOT / d).rglob(pattern)))
    return [p for p in out if "__pycache__" not in p.parts]
