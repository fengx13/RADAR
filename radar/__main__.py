"""Run the installed ED pathway on a synthetic fixture or an authorized site input."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import sys

PATHWAY = "3e2a122455a93820e316617f9ff03311feb2fbbd"
CARD = "65503aa55579ca782fc5b21a28d3ea9d4239454a"
MODEL = "claude-haiku-5-5"
SWITCHES = ("--risk-assist", "--reassess-after-decision", "--reassess-early", "--tx1-subgroups")
ENV = {"sepsis": "RADAR_RISK_MODEL", "infection": "RADAR_INFECTION_MODEL", "icu": "RADAR_ICU_MODEL",
       "score": "RADAR_SCORE_MODEL", "confidence": "RADAR_CONFIDENCE_MODEL"}
TIMES = {0, .5, 1, 3, 6}
CARD_ROLES = ("score", "confidence", "icu")
FIXTURE = Path(__file__).resolve().parent / "tests" / "fixtures" / "pipeline_synthetic_cases.json"


@contextmanager
def environment(changes):
    before = {name: os.environ.get(name) for name in changes}
    def set_values(values):
        for key, value in values.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = str(value)
    try:
        set_values(changes)
        yield
    finally:
        set_values(before)


def verified_file(root, entry):
    if not isinstance(entry, dict) or not isinstance(entry.get("file"), str):
        raise ValueError("each artifact needs file and sha256")
    name = Path(entry["file"])
    path = (root / name).resolve()
    if name.is_absolute() or root not in path.parents or not path.is_file():
        raise ValueError(f"missing or invalid local artifact: {name.name}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != entry.get("sha256"):
        raise ValueError(f"SHA-256 mismatch: {name.name}")
    return path, digest


def site_manifest(manifest, site):
    spec = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or spec.get("site") != site:
        raise ValueError("model manifest site differs from --site")
    return spec


def card_assets(manifest, spec):
    """PY-233: resolve all three card models from one site, never ambient settings."""
    entries = spec.get("review_models", spec.get("artifacts"))
    if not isinstance(entries, dict) or not set(CARD_ROLES) <= entries.keys():
        raise ValueError("site review models require score, confidence and icu")
    if "review_models" in spec and set(entries) != set(CARD_ROLES):
        raise ValueError("unexpected review model role")
    bindings, record = {}, {}
    for role in CARD_ROLES:
        path, digest = verified_file(manifest.resolve().parent, entries[role])
        bindings[ENV[role]] = path
        record[role] = {"file": path.name, "sha256": digest, "site_specific": True}
    if len(set(bindings.values())) != len(CARD_ROLES):
        raise ValueError("each card model role requires its own artifact")
    return bindings, record


def site_assets(manifest, site, case_ids, *, spec=None):
    """Bind files to a site before any estimator is loaded or client is created."""
    if spec is None:
        spec = site_manifest(manifest, site)
    artifacts = spec.get("artifacts")
    if not isinstance(artifacts, dict) or set(artifacts) != set(ENV):
        raise ValueError("artifacts must name sepsis, infection, icu, score and confidence")
    if "disposition" not in spec:
        raise ValueError("declare disposition explicitly: null (off) or the matching triage lookup")
    root = manifest.resolve().parent
    bindings, hashes = {}, {}
    for role, variable in ENV.items():
        path, hashes[role] = verified_file(root, artifacts[role])
        bindings[variable] = path
    if len(set(bindings.values())) != len(ENV):
        raise ValueError("each model role requires its own artifact")
    dispo = spec["disposition"]
    if dispo is not None:
        from radar.pipeline.level_of_care import SITE_FILES
        if not isinstance(dispo, dict) or not isinstance(dispo.get("predictions"), list):
            raise ValueError("disposition requires a decision file and site prediction files")
        decision, hashes["disposition"] = verified_file(root, dispo.get("decision"))
        if decision.name != "decision.json":
            raise ValueError("expected disposition decision.json")
        rules = json.loads(decision.read_text(encoding="utf-8"))
        if not isinstance(rules.get("icu_threshold"), (int, float)) or not 0 <= rules["icu_threshold"] <= 1:
            raise ValueError("invalid disposition decision.json")
        listed, covered = set(), {}
        for entry in dispo["predictions"]:
            path, digest = verified_file(root, entry)
            if path.parent != decision.parent or not path.name.startswith(
                tuple("triage_predictions_" + prefix for prefix in SITE_FILES[site])
            ) or path.suffix != ".json":
                raise ValueError("unexpected site or location for triage predictions")
            listed.add(path)
            hashes[path.name] = digest
            for cid, probs in json.loads(path.read_text(encoding="utf-8"))["predictions"].items():
                if cid in covered and probs != covered[cid]:
                    raise ValueError("conflicting triage predictions for the same visit")
                covered[cid] = probs
        actual = {f for f in decision.parent.glob("triage_predictions_*.json")
                  if f.name[len("triage_predictions_"):].startswith(SITE_FILES[site])}
        if not listed or actual != listed or not set(case_ids) <= covered.keys():
            raise ValueError("triage lookup incomplete or contains an unbound site file")
        bindings.update(RADAR_DISPO_MODEL=decision.parent, RADAR_DISPO_SITE=site)
    return bindings, hashes


def check_risk_estimator(role, target, legacy_sepsis=False):
    from radar.pipeline import risk_floor
    bundle = risk_floor.bundle(ENV[role])
    # Before PY-220 fit_floor trained on Sepsis-3 only and did not serialize a target.
    legacy = (legacy_sepsis and role == "sepsis" and isinstance(bundle, dict)
              and set(bundle) == {"times", "target_sensitivity", "n_train", "excluded_holdout", "versions"}
              and bundle["target_sensitivity"] == .90 and bundle["n_train"] > 0)
    if not bundle or (bundle.get("target") != target and not legacy) or set(bundle.get("times", {})) != TIMES:
        raise ValueError(f"{role}: wrong target or checkpoint models")
    for record in bundle["times"].values():
        if not record.get("columns") or not callable(getattr(record.get("model"), "predict_proba", None)):
            raise ValueError(f"{role}: invalid estimator or feature list")
        if not math.isfinite(float(record["threshold"])) or not 0 <= record["threshold"] <= 1:
            raise ValueError(f"{role}: invalid fitted threshold")


def icu_target(site):
    return "outcomes.dsp_icu_transfer_12h" if site == "mimic" else "outcomes.dsp_icu"


def check_card_estimators(site):
    from radar.evaluation.review.sim_cases.build_prerun_cards import _model
    check_risk_estimator("icu", icu_target(site))
    scores = _model(ENV["score"]).get("times", {})
    if set(scores) != TIMES or not all(callable(getattr(m, "predict_proba", None)) for m in scores.values()):
        raise ValueError("invalid time-specific RADAR score")
    conf = _model(ENV["confidence"])
    fit_icu = (conf.get("fitted") or {}).get("icu_model")
    if fit_icu and fit_icu != Path(os.environ[ENV["icu"]]).name:
        raise ValueError("card ICU model differs from confidence fit provenance")
    for family in ("A2", "A3", "A4", "R1", "R2", "R3", "R4"):
        if not conf.get("columns", {}).get(family) or not callable(
            getattr(conf.get("models", {}).get(family), "predict_proba", None)
        ):
            raise ValueError(f"missing fitted confidence family: {family}")


def saved_card(run, case, input_hash, site):
    from radar.evaluation.review.sim_cases.build_prerun_cards import card
    meta = run["meta"]
    if meta.get("dry_run") is not False or meta.get("input_sha256") != input_hash:
        raise ValueError("saved run must be non-demo and bound to this exact input file")
    declared = (meta.get("release") or {}).get("site")
    if declared is not None and declared != site:
        raise ValueError("saved run belongs to a different site")
    rows = [r for r in run["results"] if r.get("case_id") == case["case_id"]]
    if len(rows) != 1 or rows[0].get("status") == "runner_error":
        raise ValueError("visit missing, duplicated or failed in the saved run")
    return card(rows[0], case)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="radar", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, help_text in (("demo", "offline replay on bundled synthetic visits"),
                            ("check", "check a trusted site bundle and input without contacting a model"),
                            ("card", "rebuild one fitted card from an existing site run offline"),
                            ("run", "run the pathway and build fitted recommendation cards")):
        cmd = commands.add_parser(name, help=help_text)
        if name != "check":
            cmd.add_argument("--out", type=Path, required=True, help="new local output JSON")
        if name != "demo":
            cmd.add_argument("--site", choices=("mimic", "mcmed"), required=True)
            cmd.add_argument("--input", type=Path, required=True, help="assembled longitudinal JSON")
            cmd.add_argument("--models", type=Path, required=True, help="local trusted site manifest")
        if name == "run":
            cmd.add_argument("--allow-api", action="store_true", help="allow requests to Anthropic")
        if name == "card":
            cmd.add_argument("--from-run", type=Path, required=True, help="unaltered saved pathway JSON")
            cmd.add_argument("--case-id", required=True, help="one visit in that run and input")
    args = parser.parse_args(argv)
    demo = args.command == "demo"
    if args.command == "run" and not args.allow_api:
        parser.error("run requires --allow-api; use check for an offline preflight")
    infile = FIXTURE if demo else args.input.resolve()
    out = args.out.resolve() if args.command != "check" else None
    if out is not None and out.exists():
        parser.error("output already exists; choose a new --out")
    base = dict.fromkeys((*ENV.values(), "RADAR_DISPO_MODEL", "RADAR_DISPO_SITE", "RADAR_CALL_CACHE",
                          "RADAR_RUN_STATE_FILE", "RADAR_INPUT_VERSION", "RADAR_CODE_COMMIT"))
    base.update(RADAR_DISABLE_DOTENV="1", RADAR_TRANSIENT_RETRIES="0", RADAR_DATA=FIXTURE.parent,
                RADAR_OUTPUT=out.parent if out else FIXTURE.parent)
    with environment(base):
        from radar.common.policy_integrity import check_snapshot, reference_tables
        from radar.pipeline import run_pipeline_vnext as pipeline
        from radar.pipeline.pipeline_batch import validate_longitudinal_cases, write_output
        try:
            policy = check_snapshot()
            if policy["mismatches"]:
                raise ValueError("installed knowledge or policy differs from the study snapshot")
            if not demo:
                from radar.pipeline.level_of_care import site_of
                file_site = site_of(infile)
                if file_site and file_site != args.site:
                    raise ValueError("recognized input filename belongs to a different site")
            input_hash = hashlib.sha256(infile.read_bytes()).hexdigest()
            cases = pipeline.load_cases(infile)
            validate_longitudinal_cases(cases)
            case_ids = [c["case_id"] for c in cases]
            spec = {} if demo else site_manifest(args.models, args.site)
            review, model_record = ({}, {}) if demo else card_assets(args.models, spec)
            if not demo:
                with environment(review):
                    check_card_estimators(args.site)
                    if args.command == "card":
                        selected = [c for c in cases if c["case_id"] == args.case_id]
                        if len(selected) != 1:
                            raise ValueError("visit missing or duplicated in the input")
                        with args.from_run.open("rb") as f:
                            run_bytes = f.read()
                        shown = saved_card(json.loads(run_bytes), selected[0], input_hash, args.site)
                        write_output(out, {"review_card": shown, "meta": {"mode": "saved_trajectory",
                            "site": args.site, "card_source": CARD, "card_models": model_record,
                            "input_sha256": input_hash, "run_sha256": hashlib.sha256(run_bytes).hexdigest()}})
                        return 0
            bindings, hashes = ({}, {}) if demo else site_assets(args.models, args.site, case_ids, spec=spec)
            with environment(bindings):
                if not demo:
                    check_risk_estimator("sepsis", "sep3", spec["artifacts"]["sepsis"].get("target") == "sep3")
                    check_risk_estimator("infection", "suspected_infection")
                    check_risk_estimator("icu", icu_target(args.site))
                    reference_tables(require_study=True)
                if args.command == "check":
                    print(f"{args.site}: {len(cases)} input visit(s), model roles and hashes checked; no API calls.")
                    return 0
                flags = ["--dry-run"] if demo else ["--model", MODEL, "--provider", "anthropic"]
                if not demo and args.site == "mimic":
                    for field in ("patient_state.oxygen_requirement", "treatment_state.fluids"):
                        flags.extend(("--deployment-unavailable", field))
                code = pipeline.main(["--infile", str(infile), "--out", str(out), *SWITCHES, *flags])
                payload = json.loads(out.read_text(encoding="utf-8"))
                meta = payload["meta"]
                if meta.get("input_sha256") != input_hash:
                    raise ValueError("input changed after validation; original run retained without cards")
                meta["release"] = {"mode": "synthetic_stub" if demo else "site_model",
                                   "pathway_source": PATHWAY, "site": None if demo else args.site,
                                   "guideline_edition": policy["reference_set"],
                                   "artifact_sha256": hashes, "card_source": None if demo else CARD,
                                   "card_models": model_record,
                                   "triage_lookup": "RADAR_DISPO_MODEL" in bindings}
                # Save the original pathway even if post-run card projection fails.
                write_output(out, payload)
                if not demo:
                    from radar.evaluation.review.sim_cases.build_prerun_cards import card
                    by_id = {c["case_id"]: c for c in cases}
                    with environment(review):
                        for result in payload["results"]:
                            if result.get("status") != "runner_error":
                                result["review_card"] = card(result, by_id[result["case_id"]])
                    write_output(out, payload)
                return code
        except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            parser.exit(2, f"radar: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
