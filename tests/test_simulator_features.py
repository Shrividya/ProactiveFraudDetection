from collections import Counter

from fraud.features import FEATURES, compute_features
from fraud.simulator import PosSimulator
from fraud.store import Store

T0 = 1_780_000_000.0


def test_simulator_generates_all_patterns():
    events = PosSimulator(seed=3, start_ts=T0).generate(12)
    scen = Counter(e["_scenario"] for e in events)
    for s in ["legit", "legit_small", "legit_big", "card_testing_probe", "ring_probe", "impossible_travel",
              "high_value"]:
        assert scen[s] > 0, s
    assert 0.01 < sum(e["_label"] for e in events) / len(events) < 0.15
    assert [e["ts"] for e in events] == sorted(e["ts"] for e in events)


def _txn(ts, card="C000001", lat=40.71, lon=-74.0, amount=20.0, entry="chip", terminal="T00001"):
    return {"txn_id": f"x{ts}", "ts": ts, "card_id": card, "terminal_id": terminal, "merchant_id": "M0001",
            "merchant_name": "m", "mcc": "5411", "amount": amount, "city": "c", "lat": lat, "lon": lon,
            "entry_mode": entry}


def test_impossible_travel_and_card_testing_features():
    store = Store(":memory:")
    first = _txn(T0)
    store.insert_txn(first, None, "APPROVE", "model", "", None)
    # Los Angeles 10 minutes later: ~3,900 km
    f = compute_features(_txn(T0 + 600, lat=34.05, lon=-118.24), store)
    assert set(f) == set(FEATURES)
    assert f["km_from_prev"] > 3500 and f["kmh_from_prev"] == 5000.0

    for i in range(3):
        store.insert_txn(_txn(T0 + 700 + i * 30, amount=1.5, entry="manual_keyed"), None, "APPROVE", "model", "", None)
    f = compute_features(_txn(T0 + 800, amount=1.0, entry="manual_keyed"), store)
    assert f["card_small_txn_10m"] == 3 and f["entry_keyed"] == 1.0


def test_genuine_cardholders_obey_physics():
    """Without fraud, no card should ever look like impossible travel."""
    store = Store(":memory:")
    sim = PosSimulator(seed=5, start_ts=T0, fraud_rate=0.0)
    travel = 0
    for txn in sim.generate(24):
        f = compute_features(txn, store)
        store.insert_txn(txn, None, "APPROVE", "model", "", None)
        assert f["kmh_from_prev"] < 900, (txn, f)
        travel += txn["_scenario"] == "legit_travel"
    assert travel > 0  # trips still happen, just feasibly


def test_production_labels_round_trip(tmp_path):
    from fraud.model import export_production_labels, production_dataset

    db, out = str(tmp_path / "f.db"), str(tmp_path / "labels.csv")
    store = Store(db)
    for txn in PosSimulator(seed=2, start_ts=T0).generate(1):
        store.insert_txn(txn, 0.1, "APPROVE", "model", "", compute_features(txn, store))
    n = export_production_labels(db, out)
    df = production_dataset(out)
    assert n == len(df) > 0 and set(FEATURES) <= set(df.columns) and set(df["label"]) <= {0, 1}
    assert production_dataset(str(tmp_path / "missing.csv")).empty


def test_simulated_time_resumes_after_previous_run(tmp_path):
    import time

    from fraud.simulator import resume_ts

    db = str(tmp_path / "f.db")
    assert resume_ts(db) >= time.time() - 1  # empty DB: start now
    future = time.time() + 3 * 3600          # a previous 30x run ended hours "ahead"
    Store(db).insert_txn(_txn(future), None, "APPROVE", "model", "", None)
    assert resume_ts(db) > future
