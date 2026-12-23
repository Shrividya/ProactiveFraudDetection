"""Model training and the MLflow champion/challenger lifecycle.

    python -m fraud.model train          # export labels, train a challenger, promote it if it wins
    python -m fraud.model export         # write labelled live traffic to data/production_labels.csv
    python -m fraud.model info           # show the current champion
    python -m fraud.model check          # verify the MLflow backend (local or Databricks)
    python -m fraud.model bench --version 8   # score an older version on the fixed benchmark

The live scorer always loads `models:/pos-fraud-scorer@champion` and hot-reloads when the alias
moves, so an Airflow retrain that beats the champion goes live without a restart.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time

import numpy as np
import pandas as pd

from fraud.config import get_settings
from fraud.features import FEATURES, compute_features
from fraud.simulator import PosSimulator
from fraud.store import Store

log = logging.getLogger("model")

TRAIN_EPOCH = 1_780_000_000.0  # fixed simulated start so datasets are reproducible
BENCHMARK_SEED = 1_000_000
BENCHMARK_HOURS = 8
BENCHMARK_VERSION = 1  # bump whenever fraud/simulator.py or fraud/features.py changes the data


def benchmark_id() -> str:
    s = get_settings()
    return f"v{BENCHMARK_VERSION}-seed{BENCHMARK_SEED}-{BENCHMARK_HOURS}h-fr{s.sim_fraud_rate}-gap{s.sim_mean_gap_s}"


def build_dataset(hours: float, seed: int) -> pd.DataFrame:
    """Replay simulated POS history through the real feature pipeline."""
    s = get_settings()
    store = Store(":memory:")
    sim = PosSimulator(seed=seed, start_ts=TRAIN_EPOCH, fraud_rate=s.sim_fraud_rate, mean_gap_s=s.sim_mean_gap_s)
    rows = []
    for txn in sim.generate(hours):
        feats = compute_features(txn, store)
        store.insert_txn(txn, None, "TRAIN", "train", "", None)
        rows.append({**feats, "label": txn["_label"], "scenario": txn["_scenario"]})
    return pd.DataFrame(rows)


def export_production_labels(db_path: str, out_path: str) -> int:
    """Write labelled live traffic (in production: confirmed chargebacks / cardholder disputes) to
    CSV for retraining. Runs on the host, next to the SQLite DB; the file is replaced atomically so
    a reader (the Airflow container) never sees half of it."""
    if not os.path.exists(db_path):
        return 0
    rows = Store(db_path).q("SELECT features, label, scenario FROM transactions "
                            "WHERE features IS NOT NULL AND label IS NOT NULL")
    df = pd.DataFrame([{**json.loads(r["features"]), "label": r["label"], "scenario": r["scenario"]}
                       for r in rows], columns=[*FEATURES, "label", "scenario"])
    tmp = f"{out_path}.tmp"
    df.to_csv(tmp, index=False)
    os.replace(tmp, out_path)
    log.info("exported %d labelled transactions to %s", len(df), out_path)
    return len(df)


def production_dataset(labels_path: str) -> pd.DataFrame:
    if not os.path.exists(labels_path):
        return pd.DataFrame()
    return pd.read_csv(labels_path, dtype={"scenario": str})


def _metrics(y: np.ndarray, p: np.ndarray, scen: pd.Series, review_t: float, decline_t: float) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score

    decline, review = p >= decline_t, (p >= review_t) & (p < decline_t)
    m = {
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "auto_decline_precision": float(y[decline].mean()) if decline.any() else 0.0,
        "auto_decline_recall": float(decline[y == 1].mean()),
        "flagged_recall": float((p[y == 1] >= review_t).mean()),   # declined or sent to the agent
        "false_decline_rate": float(decline[y == 0].mean()),
        "agent_review_rate": float(review.mean()),
    }
    for s in sorted(scen[y == 1].unique()):
        mask = (scen == s).to_numpy()
        m[f"flagged_recall__{s}"] = float((p[mask] >= review_t).mean())
    return m


def _mlflow():
    import mlflow

    s = get_settings()
    mlflow.set_tracking_uri(s.mlflow_uri)
    if s.mlflow_registry_uri:
        mlflow.set_registry_uri(s.mlflow_registry_uri)
    return mlflow


def check_backend() -> None:
    """Verify MLflow is reachable; on Databricks also the login and the Unity Catalog schema."""
    s = get_settings()
    mlflow = _mlflow()
    print(f"tracking: {s.mlflow_uri}  registry: {s.mlflow_registry_uri or s.mlflow_uri}")
    if s.on_databricks:
        from databricks.sdk import WorkspaceClient
        from databricks.sdk.errors import NotFound

        w = WorkspaceClient()
        print(f"logged in to {w.config.host} as {w.current_user.me().user_name}")
        try:
            w.schemas.get(f"{s.uc_catalog}.{s.uc_schema}")
            print(f"schema {s.uc_catalog}.{s.uc_schema} exists")
        except NotFound:
            try:
                w.catalogs.get(s.uc_catalog)
            except NotFound:
                names = sorted(c.name for c in w.catalogs.list() if c.name)
                raise SystemExit(
                    f"catalog '{s.uc_catalog}' does not exist in this workspace. "
                    f"Available catalogs: {', '.join(names) or '(none)'}. "
                    f"Set FRAUD_UC_CATALOG to one of them (e.g. in .env) and re-run."
                ) from None
            w.schemas.create(name=s.uc_schema, catalog_name=s.uc_catalog)
            print(f"created schema {s.uc_catalog}.{s.uc_schema}")
    for name in (s.experiment, s.agent_experiment):
        print(f"experiment {name}: id {mlflow.set_experiment(name).experiment_id}")
    print(f"model {s.model_name} champion: {champion_version()}")


def train(train_hours: float = 24, valid_hours: float = 8, seed: int | None = None,
          include_production: bool = True) -> dict:
    from mlflow.models import infer_signature
    from mlflow.tracking import MlflowClient
    from sklearn.ensemble import HistGradientBoostingClassifier

    s = get_settings()
    mlflow = _mlflow()
    mlflow.set_experiment(s.experiment)
    seed = seed if seed is not None else int(time.time()) % 10_000

    t0 = time.time()
    train_df = build_dataset(train_hours, seed)
    prod_df = production_dataset(s.labels_path) if include_production else pd.DataFrame()
    if not prod_df.empty:
        train_df = pd.concat([train_df, prod_df], ignore_index=True)
    # unseen seed = unseen traffic, attacks and fence merchants (the card universe is fixed)
    valid_df = build_dataset(valid_hours, seed + 50_000)
    # the same data for every version: for comparing versions, not for the promotion gate
    bench_df = build_dataset(BENCHMARK_HOURS, BENCHMARK_SEED)
    bench_id = benchmark_id()
    log.info("datasets built in %.1fs: train=%d (prod=%d) valid=%d bench=%d",
             time.time() - t0, len(train_df), len(prod_df), len(valid_df), len(bench_df))

    params = {"max_iter": 300, "learning_rate": 0.08, "max_leaf_nodes": 31,
              "l2_regularization": 1.0, "random_state": seed}
    model = HistGradientBoostingClassifier(**params)
    X, y = train_df[FEATURES], train_df["label"].to_numpy()
    Xv, yv = valid_df[FEATURES], valid_df["label"].to_numpy()

    with mlflow.start_run(run_name=f"challenger-seed{seed}") as run:
        mlflow.log_params({**params, "train_rows": len(X), "prod_rows": len(prod_df), "valid_rows": len(Xv),
                           "fraud_rate_train": round(float(y.mean()), 4), "features": ",".join(FEATURES),
                           "review_threshold": s.review_threshold, "decline_threshold": s.decline_threshold})
        model.fit(X, y)
        pv = model.predict_proba(Xv)[:, 1]
        metrics = _metrics(yv, pv, valid_df["scenario"], s.review_threshold, s.decline_threshold)
        mlflow.log_metrics(metrics)
        pb = model.predict_proba(bench_df[FEATURES])[:, 1]
        bench_metrics = _metrics(bench_df["label"].to_numpy(), pb, bench_df["scenario"],
                                 s.review_threshold, s.decline_threshold)
        mlflow.log_metrics({f"bench_{k}": v for k, v in bench_metrics.items()})
        mlflow.log_param("benchmark_id", bench_id)
        info = mlflow.sklearn.log_model(
            model, name="model", registered_model_name=s.model_name,
            signature=infer_signature(Xv, pv), input_example=Xv.head(3),
            # skops serialisation: we trained this model ourselves, so trust its tree type explicitly
            skops_trusted_types=["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"],
        )
        version = str(info.registered_model_version)

    client = MlflowClient()
    champ_pr, champ_version = None, None
    try:
        champ_version = str(client.get_model_version_by_alias(s.model_name, s.model_alias).version)
    except Exception:
        # normal on the very first run: no model carries the alias yet
        log.warning("no champion found for %s@%s; challenger v%s will be promoted",
                    s.model_name, s.model_alias, version, exc_info=True)

    champ_eval_failed = False
    if champ_version is not None:
        try:
            champ_model = mlflow.sklearn.load_model(f"models:/{s.model_name}/{champ_version}")
            from sklearn.metrics import average_precision_score
            champ_pr = float(average_precision_score(yv, champ_model.predict_proba(Xv)[:, 1]))
        except Exception:
            champ_eval_failed = True
            log.exception("could not score champion v%s; refusing to promote challenger v%s",
                          champ_version, version)

    if champ_eval_failed:
        promoted = False
    else:
        promoted = champ_pr is None or metrics["pr_auc"] >= champ_pr + 0.002
    # fresh_pr_auc: this run's own fresh set (what the gate used); bench_pr_auc: comparable across versions
    client.set_model_version_tag(s.model_name, version, "fresh_pr_auc", f"{metrics['pr_auc']:.4f}")
    client.set_model_version_tag(s.model_name, version, "bench_pr_auc", f"{bench_metrics['pr_auc']:.4f}")
    client.set_model_version_tag(s.model_name, version, "benchmark_id", bench_id)
    client.set_model_version_tag(s.model_name, version, "challenger_vs_champion",
                                 f"{metrics['pr_auc']:.4f} vs "
                                 + ("champion unscorable" if champ_eval_failed
                                    else str(champ_pr if champ_pr is None else round(champ_pr, 4))))
    if promoted:
        client.set_registered_model_alias(s.model_name, s.model_alias, version)
    result = {"run_id": run.info.run_id, "version": version, "pr_auc": round(metrics["pr_auc"], 4),
              "bench_pr_auc": round(bench_metrics["pr_auc"], 4), "benchmark_id": bench_id,
              "champion_version_before": champ_version, "champion_pr_auc_before": champ_pr,
              "promoted": promoted, "champion_eval_failed": champ_eval_failed, "metrics": {k: round(v, 4) for k, v in metrics.items()}}
    log.info("training result: %s", json.dumps(result, indent=2))
    return result


def load_champion():
    """Return (model, version) for the current champion."""
    from mlflow.tracking import MlflowClient

    s = get_settings()
    mlflow = _mlflow()
    version = MlflowClient().get_model_version_by_alias(s.model_name, s.model_alias).version
    model = mlflow.sklearn.load_model(f"models:/{s.model_name}/{version}")
    return model, str(version)


def score_on_benchmark(version: str) -> float:
    """Score an existing registered version on the benchmark and tag it, so versions trained before
    the benchmark existed can be compared too. Only the version's tags change, not its run."""
    from sklearn.metrics import average_precision_score
    from mlflow.tracking import MlflowClient

    s = get_settings()
    mlflow = _mlflow()
    model = mlflow.sklearn.load_model(f"models:/{s.model_name}/{version}")
    bench = build_dataset(BENCHMARK_HOURS, BENCHMARK_SEED)
    pr = float(average_precision_score(bench["label"], model.predict_proba(bench[FEATURES])[:, 1]))
    client = MlflowClient()
    client.set_model_version_tag(s.model_name, version, "bench_pr_auc", f"{pr:.4f}")
    client.set_model_version_tag(s.model_name, version, "benchmark_id", benchmark_id())
    print(f"model v{version} benchmark PR-AUC {pr:.4f} ({benchmark_id()})")
    return pr


def champion_version() -> str | None:
    from mlflow.tracking import MlflowClient

    s = get_settings()
    _mlflow()
    try:
        return str(MlflowClient().get_model_version_by_alias(s.model_name, s.model_alias).version)
    except Exception:
        return None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "export", "info", "check", "bench"])
    p.add_argument("--hours", type=float, default=24)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--version", help="bench: the registered model version to score on the benchmark")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    s = get_settings()
    if args.cmd in ("train", "export"):
        export_production_labels(s.db_path, s.labels_path)
    if args.cmd == "train":
        train(train_hours=args.hours, seed=args.seed)
    elif args.cmd == "info":
        print("champion version:", champion_version())
    elif args.cmd == "check":
        check_backend()
    elif args.cmd == "bench":
        if not args.version:
            p.error("bench needs --version")
        score_on_benchmark(args.version)


if __name__ == "__main__":
    main()
