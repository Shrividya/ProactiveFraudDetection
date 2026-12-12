"""Central configuration. Every value can be overridden with an environment variable."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Kafka topics -----------------------------------------------------------------
TOPIC_TRANSACTIONS = "pos.transactions"   # raw POS authorisation requests (key = card_id)
TOPIC_REVIEW = "fraud.review"             # grey-zone transactions held for the Investigator agent
TOPIC_DECISIONS = "fraud.decisions"       # final decision per transaction (model or agent)
TOPIC_ACTIONS = "fraud.actions"           # agent actions: block card, watchlist merchant, ...
ALL_TOPICS = [TOPIC_TRANSACTIONS, TOPIC_REVIEW, TOPIC_DECISIONS, TOPIC_ACTIONS]


def _env(name: str, default: str) -> str:
    return os.getenv(name) or default  # empty counts as unset (docker-compose passes ${VAR:-})


@dataclass(frozen=True)
class Settings:
    # Infrastructure
    kafka_bootstrap: str = field(default_factory=lambda: os.getenv("KAFKA_BOOTSTRAP", "localhost:9094"))
    mlflow_uri: str = field(default_factory=lambda: _env("MLFLOW_TRACKING_URI", "http://localhost:5001"))
    # Databricks only
    uc_catalog: str = field(default_factory=lambda: _env("FRAUD_UC_CATALOG", "main"))
    uc_schema: str = field(default_factory=lambda: _env("FRAUD_UC_SCHEMA", "fraud"))
    databricks_experiment_dir: str = field(default_factory=lambda: _env("FRAUD_DATABRICKS_EXPERIMENT_DIR", "/Shared"))
    db_path: str = field(default_factory=lambda: os.getenv("FRAUD_DB", str(ROOT / "data" / "fraud.db")))
    # Labelled live traffic exported from db_path for retraining. Airflow reads this file and never
    # opens the SQLite DB: SQLite WAL cannot be shared safely across the Docker VM boundary.
    labels_path: str = field(default_factory=lambda: os.getenv("FRAUD_LABELS", str(ROOT / "data" / "production_labels.csv")))

    # Model registry
    model_name: str = field(default_factory=lambda: os.getenv("FRAUD_MODEL_NAME", "pos-fraud-scorer"))
    model_alias: str = "champion"
    experiment: str = field(default_factory=lambda: os.getenv("FRAUD_EXPERIMENT", "pos-fraud-detection"))
    agent_experiment: str = field(default_factory=lambda: os.getenv("FRAUD_AGENT_EXPERIMENT", "fraud-agents"))

    # Scoring policy: score < review -> APPROVE, review..decline -> HOLD (agent), >= decline -> DECLINE
    review_threshold: float = field(default_factory=lambda: float(os.getenv("FRAUD_REVIEW_THRESHOLD", "0.30")))
    decline_threshold: float = field(default_factory=lambda: float(os.getenv("FRAUD_DECLINE_THRESHOLD", "0.90")))

    # Agents
    agent_mode: str = field(default_factory=lambda: os.getenv("FRAUD_AGENT_MODE", "auto"))  # auto | llm | rules
    agent_model: str = field(default_factory=lambda: os.getenv("FRAUD_AGENT_MODEL", "claude-haiku-5-5"))
    agent_effort: str = field(default_factory=lambda: os.getenv("FRAUD_AGENT_EFFORT", "medium"))
    agent_max_turns: int = field(default_factory=lambda: int(os.getenv("FRAUD_AGENT_MAX_TURNS", "8")))
    investigator_workers: int = field(default_factory=lambda: int(os.getenv("FRAUD_INVESTIGATOR_WORKERS", "4")))

    # Guardrails: an agent may bulk-block at most this many cards per rolling window (real seconds);
    # anything beyond that budget is queued for human approval.
    max_auto_block_cards: int = field(default_factory=lambda: int(os.getenv("FRAUD_MAX_AUTO_BLOCK", "25")))
    auto_block_window_s: float = field(default_factory=lambda: float(os.getenv("FRAUD_AUTO_BLOCK_WINDOW", "600")))

    # Simulation: simulated seconds per real second, mean simulated seconds between transactions
    sim_speed: float = field(default_factory=lambda: float(os.getenv("FRAUD_SIM_SPEED", "30")))
    sim_mean_gap_s: float = field(default_factory=lambda: float(os.getenv("FRAUD_SIM_MEAN_GAP", "4")))
    sim_fraud_rate: float = field(default_factory=lambda: float(os.getenv("FRAUD_SIM_FRAUD_RATE", "0.012")))

    # Sentinel sweep cadence in simulated minutes (live mode); Airflow runs it on its own schedule
    sentinel_every_sim_min: float = field(default_factory=lambda: float(os.getenv("FRAUD_SENTINEL_EVERY", "10")))

    def __post_init__(self) -> None:
        if self.on_databricks:
            if "." not in self.model_name:  # Unity Catalog wants catalog.schema.model, no hyphens
                name = self.model_name.replace("-", "_")
                object.__setattr__(self, "model_name", f"{self.uc_catalog}.{self.uc_schema}.{name}")
            base = self.databricks_experiment_dir.rstrip("/")
            for attr in ("experiment", "agent_experiment"):
                if not getattr(self, attr).startswith("/"):
                    object.__setattr__(self, attr, f"{base}/{getattr(self, attr)}")

    @property
    def on_databricks(self) -> bool:
        return self.mlflow_uri.startswith("databricks")

    @property
    def mlflow_registry_uri(self) -> str | None:
        if self.on_databricks:
            return _env("MLFLOW_REGISTRY_URI", "databricks-uc")
        return None

    @property
    def mlflow_ui_url(self) -> str:
        if self.on_databricks:
            host = os.getenv("DATABRICKS_HOST", "").rstrip("/")
            return f"{host}/ml/experiments" if host else "Databricks workspace"
        return self.mlflow_uri


def get_settings() -> Settings:
    return Settings()
