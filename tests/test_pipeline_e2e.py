"""End-to-end on the in-memory bus with rules agents: no Docker, no API key."""

from fraud.agents.investigator import Investigator
from fraud.agents.sentinel import Sentinel
from fraud.metrics import summary
from fraud.simulator import PosSimulator
from fraud.store import Store


class _StubModel:
    """Scores like a cautious card-centric model so the test needs no MLflow server."""
    version = "test"

    def maybe_reload(self):
        pass

    def score(self, f):
        s = 0.05
        s += 0.5 if f["kmh_from_prev"] > 900 else 0
        s += 0.3 if f["card_small_txn_10m"] >= 2 else 0
        s += 0.35 if f["amount_vs_expected"] > 4 and f["mcc_risk"] >= 0.5 else 0
        return min(s, 0.99)


def test_rules_pipeline_prevents_fraud(tmp_path, monkeypatch):
    monkeypatch.setenv("FRAUD_DB", str(tmp_path / "f.db"))
    from fraud.scorer import decide

    store = Store(str(tmp_path / "f.db"))
    inv, sen = Investigator(store), Sentinel(store)
    model = _StubModel()
    sim = PosSimulator(seed=11, start_ts=1_780_000_000.0)
    last_sweep = None
    for txn in sim.generate(8):
        out = decide(txn, store, model)
        if out["decision"] == "HOLD":
            inv.investigate({**out, "txn": {k: v for k, v in txn.items() if not k.startswith("_")}})
        if last_sweep is None or txn["ts"] - last_sweep >= 600:
            last_sweep = txn["ts"]
            sen.sweep(txn["ts"])

    m = summary(store)
    assert m["fraud_attempts"] > 50
    assert m["prevented_before_it_happened"]["sentinel"]["txns"] > 0, m
    assert m["fraud_catch_rate"] > 0.6, m
    assert store.q("SELECT COUNT(*) AS n FROM cases WHERE kind='investigation'")[0]["n"] > 0
    precision = m["card_block_precision"].get("sentinel/blocked")
    assert precision and precision["truly_compromised"] / precision["cards"] >= 0.8, precision
