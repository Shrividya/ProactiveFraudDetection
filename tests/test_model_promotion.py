"""Champion/challenger gate against a throwaway local MLflow registry (SQLite in tmp_path, no server)."""

import logging

import pytest

mlflow = pytest.importorskip("mlflow")


@pytest.fixture
def local_registry(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # run artifacts land in tmp_path/mlruns
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setenv("FRAUD_MODEL_NAME", "test-fraud-scorer")
    monkeypatch.setenv("FRAUD_EXPERIMENT", "test-promotion")


def _train(seed):
    from fraud.model import train

    return train(train_hours=1, valid_hours=1, seed=seed, include_production=False)


def test_unscorable_champion_blocks_promotion(local_registry, monkeypatch, caplog):
    from mlflow.tracking import MlflowClient

    first = _train(seed=1)
    assert first["promoted"] and first["champion_version_before"] is None

    def broken_load(*args, **kwargs):
        raise RuntimeError("registry unavailable")

    monkeypatch.setattr(mlflow.sklearn, "load_model", broken_load)
    with caplog.at_level(logging.ERROR, logger="model"):
        second = _train(seed=2)

    assert second["champion_eval_failed"] is True
    assert second["promoted"] is False
    assert second["champion_version_before"] == first["version"]

    client = MlflowClient()
    assert str(client.get_model_version_by_alias("test-fraud-scorer", "champion").version) == first["version"]
    tags = client.get_model_version("test-fraud-scorer", second["version"]).tags
    assert tags["challenger_vs_champion"].endswith("champion unscorable")

    failure = [r for r in caplog.records if "could not score champion" in r.getMessage()]
    assert failure and "registry unavailable" in caplog.text  # the exception itself is logged


def test_versions_share_a_comparable_benchmark(local_registry, monkeypatch):
    import fraud.model as fm
    from mlflow.tracking import MlflowClient
    from sklearn.metrics import average_precision_score

    monkeypatch.setattr(fm, "BENCHMARK_HOURS", 1)  # keep the test fast
    first, second = _train(seed=1), _train(seed=2)

    client = MlflowClient()
    t1 = client.get_model_version("test-fraud-scorer", first["version"]).tags
    t2 = client.get_model_version("test-fraud-scorer", second["version"]).tags
    assert t1["benchmark_id"] == t2["benchmark_id"] == first["benchmark_id"]
    assert t1["bench_pr_auc"] == f"{first['bench_pr_auc']:.4f}"
    assert t1["fresh_pr_auc"] == f"{first['pr_auc']:.4f}"

    # the benchmark is regenerated from its seed: rebuilding it reproduces v1's score exactly
    bench = fm.build_dataset(fm.BENCHMARK_HOURS, fm.BENCHMARK_SEED)
    v1 = mlflow.sklearn.load_model(f"models:/test-fraud-scorer/{first['version']}")
    rescored = average_precision_score(bench["label"], v1.predict_proba(bench[fm.FEATURES])[:, 1])
    assert round(float(rescored), 4) == first["bench_pr_auc"]


def test_score_on_benchmark_matches_training_score(local_registry, monkeypatch):
    import fraud.model as fm
    from mlflow.tracking import MlflowClient

    monkeypatch.setattr(fm, "BENCHMARK_HOURS", 1)
    first = _train(seed=1)
    client = MlflowClient()
    client.delete_model_version_tag("test-fraud-scorer", first["version"], "bench_pr_auc")  # as an old version

    assert round(fm.score_on_benchmark(first["version"]), 4) == first["bench_pr_auc"]
    tags = client.get_model_version("test-fraud-scorer", first["version"]).tags
    assert tags["bench_pr_auc"] == f"{first['bench_pr_auc']:.4f}"
    assert tags["benchmark_id"] == fm.benchmark_id()
