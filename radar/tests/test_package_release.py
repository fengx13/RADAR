"""Public install checks; fitted test doubles live only in pytest's temporary directory."""
import hashlib
import json
import pickle
from unittest.mock import patch

import numpy as np
import pytest
import sklearn
from sklearn.dummy import DummyClassifier

from radar import __main__ as cli


def dumped(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


@pytest.fixture
def assets(tmp_path):
    model = DummyClassifier(strategy="prior").fit([[0], [1]], [0, 1])
    entry = {"model": model, "columns": ["sbp"], "threshold": .5}
    times = {t: entry for t in cli.TIMES}
    versions = {"sklearn": sklearn.__version__, "numpy": np.__version__}
    families = ("R1", "R2", "R3", "R4", "A2", "A3", "A4")
    data = {k: {"target": target, "times": times, "versions": versions} for k, target in
            (("sepsis", "sep3"), ("infection", "suspected_infection"), ("icu", "outcomes.dsp_icu_transfer_12h"))}
    data.update(score={"times": {t: model for t in cli.TIMES}},
                confidence={"models": dict.fromkeys(families, model), "columns": dict.fromkeys(families, ["cutoff"])})
    files = {}
    for key, obj in data.items():
        path = tmp_path / (key + ".pkl")
        raw = pickle.dumps(obj)
        path.write_bytes(raw)
        files[key] = {"file": path.name, "sha256": hashlib.sha256(raw).hexdigest()}
    return dumped(tmp_path / "site.json", {"site": "mimic", "artifacts": files, "disposition": None})


def args(cmd, assets, site="mimic"):
    return [cmd, "--input", str(cli.FIXTURE), "--site", site, "--models", str(assets)]


def test_demo_ignores_external_models_and_never_creates_client(tmp_path, monkeypatch):
    monkeypatch.setenv("RADAR_RISK_MODEL", str(tmp_path / "must_not_read.pkl"))
    output = tmp_path / "demo.json"
    with patch("radar.pipeline.run_pipeline_vnext.create_client", side_effect=AssertionError):
        assert cli.main(["demo", "--out", str(output)]) == 0
        with pytest.raises(SystemExit) as exc:
            cli.main(["demo", "--out", str(output)])
        assert exc.value.code == 2
    data = json.loads(output.read_text(encoding="utf-8"))
    assert data["meta"]["release"]["mode"] == "synthetic_stub"
    assert data["meta"]["release"]["artifact_sha256"] == {}
    assert data["meta"]["runner_error_count"] == 0
    assert all(data["meta"]["py218"].values())
    assert {x["status"] for x in data["results"]} == {"complete", "upstream_abstain", "t1_not_ready", "invalid"}


def test_installed_package_does_not_claim_enclosing_repo_as_its_revision(tmp_path, monkeypatch):
    from radar.common.run_provenance import _git_state
    monkeypatch.delenv("RADAR_CODE_COMMIT", raising=False)
    (tmp_path / ".git").mkdir()
    installed = tmp_path / ".venv" / "site-packages" / "radar"
    installed.mkdir(parents=True)
    with patch("subprocess.run", side_effect=AssertionError):
        assert _git_state(installed)["code_commit_source"] == "installed_package"


def test_local_check_does_not_send_and_rejects_wrong_site(assets, capsys):
    from radar.common.policy_integrity import reference_tables
    env, _ = cli.site_assets(assets, "mimic", [])
    with cli.environment(env):
        cli.check_risk_estimator("sepsis", "sep3")
        cli.check_risk_estimator("infection", "suspected_infection")
        cli.check_card_estimators("mimic")
    with patch("radar.pipeline.run_pipeline_vnext.create_client", side_effect=AssertionError):
        if reference_tables()[1] == "study":
            assert cli.main(args("check", assets)) == 0
        else:
            with pytest.raises(SystemExit) as exc:
                cli.main(args("check", assets))
            assert exc.value.code == 2 and "RADAR_GUIDELINE_DIR" in capsys.readouterr().err
        with pytest.raises(SystemExit) as exc:
            cli.main(args("check", assets, "mcmed"))
        assert exc.value.code == 2


def test_public_graph_cannot_open_a_provider_client(monkeypatch):
    from radar.common import paths, provider_compat
    from radar.common.policy_integrity import reference_tables
    monkeypatch.setattr(paths, "PARSED", paths.KNOWLEDGE / "parsed")
    assert reference_tables()[1] == "public_graph"
    with patch.object(provider_compat, "_credential", side_effect=AssertionError):
        with pytest.raises(ValueError, match="RADAR_GUIDELINE_DIR"):
            provider_compat.create_client(cli.MODEL, provider="anthropic")


def test_modified_public_source_is_not_a_valid_reference_edition(tmp_path, monkeypatch):
    from shutil import copyfile
    from radar.common import paths
    from radar.common.policy_integrity import reference_tables
    public = paths.KNOWLEDGE / "parsed"
    for name in reference_tables()[2]:
        copyfile(public / name, tmp_path / name)
    (tmp_path / "sofa2_2025_table2.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(paths, "PARSED", tmp_path)
    with pytest.raises(ValueError, match="Unrecognized or mixed"):
        reference_tables()


def test_live_requires_opt_in_and_intact_assets_before_client(assets, tmp_path):
    output = tmp_path / "live.json"
    command = args("run", assets) + ["--out", str(output)]
    with patch("radar.pipeline.run_pipeline_vnext.create_client", side_effect=AssertionError):
        with pytest.raises(SystemExit):
            cli.main(command)
        (tmp_path / "icu.pkl").write_bytes(b"not the bound estimator")
        with pytest.raises(SystemExit):
            cli.main(command + ["--allow-api"])
    assert not output.exists()


def test_swapped_model_roles_do_not_pass_a_valid_digest(assets):
    manifest = json.loads(assets.read_text())
    a = manifest["artifacts"]
    a["sepsis"], a["icu"] = a["icu"], a["sepsis"]
    dumped(assets, manifest)
    with pytest.raises(SystemExit):
        cli.main(args("check", assets))


def test_declared_site_must_match_known_input_origin(assets, tmp_path):
    infile = tmp_path / "stanford100_longitudinal_cases.json"
    infile.write_bytes(cli.FIXTURE.read_bytes())
    with pytest.raises(SystemExit):
        cli.main(["check", "--site", "mimic", "--input", str(infile), "--models", str(assets)])


def test_legacy_target_requires_both_original_format_and_attestation(assets):
    spec = cli.site_manifest(assets, "mimic")
    path = assets.parent / spec["artifacts"]["sepsis"]["file"]
    model = pickle.loads(path.read_bytes())
    del model["target"]
    model.update(target_sensitivity=.90, n_train=10, excluded_holdout=2)
    path.write_bytes(pickle.dumps(model))
    spec["artifacts"]["sepsis"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    bindings, _ = cli.site_assets(dumped(assets, spec), "mimic", [])
    with cli.environment(bindings):
        with pytest.raises(ValueError, match="wrong target"):
            cli.check_risk_estimator("sepsis", "sep3")
        cli.check_risk_estimator("sepsis", "sep3", legacy_sepsis=True)
        with cli.environment({cli.ENV["sepsis"]: bindings[cli.ENV["infection"]]}):
            with pytest.raises(ValueError, match="wrong target"):
                cli.check_risk_estimator("sepsis", "sep3", legacy_sepsis=True)


def test_card_requires_complete_site_binding_even_with_ambient_models(assets, monkeypatch):
    spec = cli.site_manifest(assets, "mimic")
    spec["review_models"] = {"score": spec["artifacts"]["score"]}
    monkeypatch.setenv(cli.ENV["confidence"], str(assets.parent / "confidence.pkl"))
    with pytest.raises(ValueError, match="require score, confidence and icu"):
        cli.card_assets(assets, spec)


def test_card_rejects_icu_different_from_recorded_confidence_fit(assets):
    spec = cli.site_manifest(assets, "mimic")
    entry = spec["artifacts"]["confidence"]
    path = assets.parent / entry["file"]
    obj = pickle.loads(path.read_bytes())
    obj["fitted"] = {"icu_model": "different-site-icu.pkl"}
    path.write_bytes(pickle.dumps(obj))
    entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    bindings, _ = cli.card_assets(assets, spec)
    with cli.environment(bindings), pytest.raises(ValueError, match="fit provenance"):
        cli.check_card_estimators("mimic")


def test_saved_card_checks_provenance_and_never_replays_or_overwrites(assets, tmp_path, monkeypatch):
    from radar.pipeline.run_pipeline_vnext import load_cases
    case = load_cases(cli.FIXTURE)[0]
    spec = cli.site_manifest(assets, "mimic")
    dumped(assets, {"site": "mimic", "review_models": {k: spec["artifacts"][k] for k in cli.CARD_ROLES}})
    monkeypatch.setenv(cli.ENV["icu"], "unused-shared-model")
    meta = {"dry_run": False, "input_sha256": hashlib.sha256(cli.FIXTURE.read_bytes()).hexdigest()}
    row = {"case_id": case["case_id"], "status": "complete"}
    run = dumped(tmp_path / "saved.json", {"meta": meta, "results": [row]})
    original = run.read_bytes()
    out = tmp_path / "card.json"
    cmd = args("card", assets) + ["--from-run", str(run), "--case-id", case["case_id"], "--out", str(out)]
    with patch("radar.pipeline.run_pipeline_vnext.main", side_effect=AssertionError), \
         patch("radar.pipeline.run_pipeline_vnext.create_client", side_effect=AssertionError):
        assert cli.main(cmd) == 0
        shown = json.loads(out.read_text(encoding="utf-8"))
        assert shown["meta"]["card_models"]["icu"]["sha256"] == spec["artifacts"]["icu"]["sha256"]
        assert shown["meta"]["run_sha256"] == hashlib.sha256(original).hexdigest()
        assert shown["review_card"]["status"] == row["status"] and run.read_bytes() == original
        assert cli.os.environ[cli.ENV["icu"]] == "unused-shared-model"
        with pytest.raises(SystemExit):
            cli.main(cmd)
        for override in ({"input_sha256": "wrong"}, {"dry_run": True}, {"release": {"site": "mcmed"}}):
            with pytest.raises(ValueError):
                cli.saved_card({"meta": {**meta, **override}, "results": [row]}, case, meta["input_sha256"], "mimic")


def test_six_hour_reassessment_uses_late_synthetic_result_only_when_available():
    from radar.pipeline import run_pipeline_vnext as pipe
    case = pipe.load_cases(cli.FIXTURE.with_name("checkpoint_replay_fixture.json"))[0]
    imaging = next(w for w in case["observed_workup"] if w["item"] == "source_imaging_or_sampling")
    imaging["result_available_time"] = 5.5
    cfg = pipe.pipeline_config(dry_run=True, risk_assist=True, observation_watch=True,
                               reassess_early=True, reassess_after_decision=True, tx1_subgroups=True)
    with cli.environment(dict.fromkeys((*cli.ENV.values(), "RADAR_DISPO_MODEL", "RADAR_DISPO_SITE"))):
        row = pipe.run_longitudinal_case(case, config=cfg)
    seen = [cp["checkpoint_id"] for cp in row["checkpoints"]
            if str(cp["checkpoint_status"]).startswith("processed")
            and any(x["item"] == imaging["item"] for x in cp["newly_available_results"])]
    assert seen == ["C6"]


def test_triage_lookup_must_be_explicit_and_cover_selected_visits(assets, tmp_path):
    spec = json.loads(assets.read_text())
    del spec["disposition"]
    with pytest.raises(ValueError, match="explicitly"):
        cli.site_assets(dumped(assets, spec), "mimic", ["fictional"])
    def entry(name, data):
        path = dumped(tmp_path / name, data)
        return {"file": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    spec["disposition"] = {
        "decision": entry("decision.json", {"icu_threshold": .8, "discharge_threshold": .9}),
        "predictions": [entry("triage_predictions_cohort_synthetic.json",
                              {"predictions": {"fictional": {"ICU": .1, "discharge": .2,
                                                             "observation": .3, "ward": .4}}})],
    }
    dumped(assets, spec)
    bindings, _ = cli.site_assets(assets, "mimic", ["fictional"])
    assert bindings["RADAR_DISPO_SITE"] == "mimic"
    with pytest.raises(ValueError, match="incomplete"):
        cli.site_assets(assets, "mimic", ["missing"])


def test_fitted_card_is_separate_from_native_synthetic_pathway(assets, tmp_path):
    from radar.pipeline import run_pipeline_vnext as pipe
    from radar.evaluation.review.sim_cases.build_prerun_cards import card
    cases = pipe.load_cases(cli.FIXTURE)
    env, _ = cli.site_assets(assets, "mimic", [case["case_id"] for case in cases])
    with cli.environment(env):
        cfg = pipe.pipeline_config(dry_run=True, risk_assist=True, reassess_after_decision=True,
                                   reassess_early=True, tx1_subgroups=True)
        cfg.observation_watch = True
        row = pipe.run_longitudinal_case(cases[0], config=cfg)
        original = json.dumps(row, sort_keys=True)
        shown = card(row, cases[0])
        assert json.dumps(row, sort_keys=True) == original
        assert shown["final_disposition"] == row["final_simulated_disposition"]
        assert shown["t0"]["agent1"]["radar_score"] == .5
        assert any(n.get("confidence_pct") == 50 or n.get("likelihood_pct") == 50
                   for n in shown["t0"]["agent1"]["nodes"])
