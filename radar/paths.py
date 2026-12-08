"""Public paths shared by the cohort scripts and the packaged runtime."""
from radar.common.paths import (
    DATA, FIXTURES, GRAPH, INPUT_DIR, INPUT_ROOT, KNOWLEDGE, MCMED_STEM, MIMIC_STEM,
    OUTPUT_DIR, PARSED, RAW_ROOT, REFERENCES, ROOT as PKG, SOURCES,
)

ROOT = PKG.parent  # historical public API: parent of the installed radar package
