# Changelog

## 0.2.0rc2 (2026-12-08)

- Sync the site-specific review card models and confidence fit provenance from `Sepsis-ED-Agent@65503aa` (PY-233). The saved A1-A4 decisions and the public clinician site are unchanged.
- Add `radar card` to rebuild a card offline from its original input and saved trajectory. Bind the site's score, confidence and ICU files by checksum, without shared model fallback.
- Support the original checksum-bound, single-target Sepsis-3 estimator when its trusted manifest identifies the target. Keep the checkpoint, version and other estimator checks.

## 0.2.0rc1 (2026-12-07)

- Package the A1 through A4 pathway, evidence timing, validators and policy from `Sepsis-ED-Agent@3e2a122`. Use `5ecf12d` for the subsequent recommendation-card and confidence presentation. Keep the existing public website and clinician review unchanged.
- Replace the former replay launcher with `radar demo` for an offline synthetic run, `radar check` for local site-model validation and `radar run` for explicitly authorized model calls. Record pathway and model provenance in the run output.
- Limit the supplemental references bundled for the demo to the 61 entries already shown in the public knowledge graph. Site runs require the full study reference directory; the demo excerpts are not a substitute.
- Check public outputs against the pinned implementation on identical synthetic inputs, including a result first available at the six-hour checkpoint. Fixed replies test the software pathway, not clinical performance.
- The installed package accepted the input structure of the existing MIMIC and Stanford v5 files (100 visits each). This was not a rerun of the v6 evaluation or a comparison of fitted scores. Patient data, site-fitted models and case-level predictions are not distributed.
