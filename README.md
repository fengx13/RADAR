# RADAR

RADAR is a research system for the emergency-department sepsis pathway. Four agents handle recognition, test selection, treatment and disposition. The replay releases recorded evidence at its available time. **Not for clinical use.**

[Interactive demo](https://fengx13.github.io/RADAR/) · [Clinician review](https://fengx13.github.io/RADAR/review/) · [Guideline graphs](https://fengx13.github.io/RADAR/kg/)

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
    "sepsis": {"file": "mimic_mac.pkl", "sha256": "..."},
    "infection": {"file": "infection_mimic_mac.pkl", "sha256": "..."},
    "icu": {"file": "icu_mimic_mac.pkl", "sha256": "..."},
    "score": {"file": "radar_score_mimic_mac.pkl", "sha256": "..."},
    "confidence": {"file": "confidence_mimic_mac.pkl", "sha256": "..."}
  },
  "disposition": null
}
```

`disposition: null` explicitly disables the separate triage-prediction lookup; use it **only for a run that did not use that lookup**. For a run that did, supply `{"decision": {"file": "triage/decision.json", "sha256": "..."}, "predictions": [{"file": "triage/triage_predictions_cohort100.json", "sha256": "..."}]}` instead. The complete selected-site lookup must cover the supplied visit IDs. Match this setting to the source run, not to a desired disposition. For Stanford, use `--site mcmed` and the matching files. Follow the fitting environment's NumPy and scikit-learn versions. Pickle files can execute code; use only artifacts from a trusted source, never files obtained with an unverified manifest.

Set `RADAR_GUIDELINE_DIR` to the complete `knowledge/parsed` directory from the study revision, including its remarks and table notes. The package checks it against the recorded hashes. A site run cannot use the shorter public excerpts.

```sh
export RADAR_GUIDELINE_DIR=/approved/Sepsis-ED-Agent/knowledge/parsed
# PowerShell: $env:RADAR_GUIDELINE_DIR = 'C:\approved\Sepsis-ED-Agent\knowledge\parsed'
radar check --site mimic --input /approved/cases.json --models /approved/models/site-manifest.json
# Only in an authorized environment, with ANTHROPIC_API_KEY set:
radar run --site mimic --input /approved/cases.json --models /approved/models/site-manifest.json --out RADAR_output/run.json --allow-api
```

`check` runs locally: it checks the installed policy, input structure, file hashes, estimator targets and checkpoint coverage without contacting a provider. It does not certify data permissions or model-service entitlement. `run` makes paid requests. Never send controlled data without authorization for that endpoint. The output retains the pathway, stop reason, model usage and a fitted recommendation card per eligible visit. The pathway source revision, card revision and artifact hashes are recorded in `meta.release`. The clinical run was recorded at `3e2a122`; later score and confidence presentation is from `5ecf12d`. Installing the code alone does not reproduce the 200 evaluation visits.

## Development

```sh
python -m pip install ".[test]"
python -m pytest radar/tests -q
```

The paper's evaluation uses credentialed MIMIC-IV-ED and MC-MED data, not the synthetic fixture. Do not place patient-level inputs, outputs, fitted artifacts, API keys or original guideline PDFs in Git.

Yanwei (Yana) Jin, Xiaodong (Sheldon) Huang and Hema Chandu · Dr. Feng Xie's Lab.
