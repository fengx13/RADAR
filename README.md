# RADAR

RADAR is a research system for the emergency-department sepsis pathway. Four agents handle recognition, test selection, treatment and disposition. The replay releases recorded evidence at its available time. **Not for clinical use.**

[Interactive demo](https://fengx13.github.io/RADAR/) · [Clinician review](https://fengx13.github.io/RADAR/review/) · [Guideline graphs](https://fengx13.github.io/RADAR/kg/)

Access Code: 6N7eUNbU4JzSsFWf

## Install and run offline

Use Python 3.10 or newer. From a fresh checkout, activate a virtual environment and install the package:

```sh
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install .
radar demo --out RADAR_output/demo.json
```

The command also works as `python -m radar demo --out RADAR_output/demo.json` outside the checkout. It runs eight bundled synthetic cases with fixed replies, no model weights, API key or network calls. Four finish with a disposition; two are not ready for treatment assessment, one abstains and one deliberately fails input validation. In the JSON, inspect `results[].checkpoints`, `status`, `stopped_at` and `stop_reason`. The demo uses the supplemental excerpts already shown in the [public knowledge graph](https://fengx13.github.io/RADAR/kg/), not full guideline collections. `meta.release` records the reference edition and the `synthetic_stub` mode. Outputs do not overwrite existing files.

## Run with site models

The study pathway uses **Claude Haiku** (`claude-haiku-5-5`, Anthropic Messages). It enables risk assistance, early reassessment, continued reassessment after the first disposition, and the antimicrobial timing subgroups. MIMIC and MC-MED use **separate fitted artifacts**. The MIMIC configuration declares oxygen requirement and ED fluids unavailable from that source. The web demo's historical Sonnet and Luna examples are not this configuration.

Supply an authorized longitudinal input JSON (one case, a list, or an object with `cases` and optional `defaults`). Each visit needs a unique `case_id`, `t0_state` and the longitudinal inputs expected by the runner. The bundled examples illustrate the structure; their engineered replies are only used in dry runs. The final pathway operates on recorded EHR history; it does not require a Patient interview.

Obtain the **trusted, site-matched** files and their checksums through the appropriate project channel. Fitted files, patient records and case-level predictions do not ship with this package. A maintainer's site manifest has the following form (replace placeholders with the supplied SHA-256 values and actual relative filenames):

```json
{
  "site": "mimic",
  "artifacts": {
    "sepsis": {"file": "vm/mimic.pkl", "sha256": "...", "target": "sep3"},
    "infection": {"file": "vm/infection_mimic.pkl", "sha256": "..."},
    "icu": {"file": "vm/icu_mimic.pkl", "sha256": "..."},
    "score": {"file": "vm/radar_score_mimic.pkl", "sha256": "..."},
    "confidence": {"file": "confidence_mimic_mac.pkl", "sha256": "..."}
  },
  "disposition": null
}
```

`disposition: null` explicitly disables the separate triage-prediction lookup; use it **only for a run that did not use that lookup**. For a run that did, supply `{"decision": {"file": "triage/decision.json", "sha256": "..."}, "predictions": [{"file": "triage/triage_predictions_cohort100.json", "sha256": "..."}]}` instead. The complete selected-site lookup must cover the supplied visit IDs. Match this setting to the source run, not to a desired disposition. For Stanford, use `--site mcmed` and the matching files. Follow the fitting environment's NumPy and scikit-learn versions. Pickle files can execute code; use only artifacts from a trusted source, never files obtained with an unverified manifest.

Set `RADAR_GUIDELINE_DIR` to the complete `knowledge/parsed` directory from the study revision, including its remarks and table notes. The package checks it against the recorded hashes. A site run cannot use the shorter public excerpts.

The supplied VM models use NumPy 2.2.6 and scikit-learn 1.7.2. Install `python -m pip install ".[review-vm]"` for these files; use the original environment for artifacts fitted elsewhere. For an unlabeled legacy pickle, the manifest maintainer must verify that it came from the original single-target Sepsis-3 fitter before declaring `"target": "sep3"`. A matching hash alone does not establish the target, and the declaration cannot override a different fitted target.

```sh
export RADAR_GUIDELINE_DIR=/approved/Sepsis-ED-Agent/knowledge/parsed
# PowerShell: $env:RADAR_GUIDELINE_DIR = 'C:\approved\Sepsis-ED-Agent\knowledge\parsed'
radar check --site mimic --input /approved/cases.json --models /approved/models/site-manifest.json
# Only in an authorized environment, with ANTHROPIC_API_KEY set:
radar run --site mimic --input /approved/cases.json --models /approved/models/site-manifest.json --out RADAR_output/run.json --allow-api
```

`check` runs locally: it checks the installed policy, input structure, file hashes, estimator targets and checkpoint coverage without contacting a provider. It does not certify data permissions or model-service entitlement. `run` makes paid requests. Never send controlled data without authorization for that endpoint. The output retains the pathway, stop reason, model usage and a fitted recommendation card per eligible visit. The clinical run was recorded at `3e2a122`; the site-specific card models follow `65503aa` (PY-233). Both revisions and model hashes are recorded in `meta.release`.

## Rebuild a card without rerunning the agents

```sh
radar card --site mcmed --input /approved/stanford100_longitudinal_cases_v6.json --from-run /approved/stanford100_vnext_run_final.json --case-id VISIT_ID --models /approved/models/mcmed.json --out RADAR_output/card.json
```

Use the exact input file named by the saved run's checksum. This command reads the existing recommendations, recomputes their displayed scores and confidence, and writes a new local file; it does not call a model service or update the clinician website. A card needs just three trusted files: the site's score, confidence and ICU models (the last is a feature of A4 confidence). Use the full site manifest above, or a card-only manifest with `site` and `review_models`, whose `score`, `confidence` and `icu` entries each contain `file` and `sha256`. In a full manifest, an explicit `review_models` block overrides these three files **only when building cards**; an incomplete block is rejected. There is no cross-site or process-wide model fallback.

For the corrected study cards, MIMIC uses the VM score and ICU models with `confidence_mimic_mac.pkl`; MC-MED uses all three MC-MED VM files. Use a separate site manifest for each. The output records the site, model filenames and hashes, source revision, and input/run checksums. Keep these files local. Installing the public code alone does not reproduce the 200 evaluation visits.

## Development

```sh
python -m pip install ".[test]"
python -m pytest radar/tests -q
```

The paper's evaluation uses credentialed MIMIC-IV-ED and MC-MED data, not the synthetic fixture. Do not place patient-level inputs, outputs, fitted artifacts, API keys or original guideline PDFs in Git.

Yanwei (Yana) Jin, Xiaodong (Sheldon) Huang and Hema Chandu · Dr. Feng Xie's Lab.
