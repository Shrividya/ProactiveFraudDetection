"""Real-time feature engineering.

The SAME function is used to build the training set (replaying simulated history through an
in-memory store) and to score live Kafka events, so there is no training/serving skew.
"""

from __future__ import annotations

import math

from fraud.reference import MCC, haversine_km, load_reference
from fraud.store import Store

FEATURES = [
    "amount_log",
    "amount_vs_expected",        # amount / (typical ticket for this MCC x cardholder spend profile)
    "amount_vs_card_max_24h",    # amount / largest purchase on this card in the last 24h
    "mcc_risk",
    "entry_keyed",
    "entry_swipe",
    "card_txn_10m",
    "card_txn_1h",
    "card_small_txn_10m",        # card-testing signal: sub-$5 purchases on this card
    "secs_since_prev",
    "km_from_prev",
    "kmh_from_prev",             # impossible-travel signal
    "km_from_home",
    # NOTE: no cross-card / terminal-level features on purpose. The transaction model is
    # card-centric (like most issuer scorers); spotting rings across many cards at one
    # terminal or merchant is the Sentinel agent's job.
]

SMALL_AMOUNT = 5.0
DAY = 86400.0


def compute_features(txn: dict, store: Store) -> dict[str, float]:
    ref = load_reference()
    card = ref.cards.get(txn["card_id"])
    ts, amount, mcc = txn["ts"], float(txn["amount"]), txn["mcc"]
    typical = MCC.get(mcc, ("", 0.3, 80))[2] * (card.spend_factor if card else 1.0)

    hist = store.card_history(txn["card_id"], before_ts=ts, window_s=DAY)
    in_10m = [h for h in hist if ts - h["ts"] <= 600]
    in_1h = [h for h in hist if ts - h["ts"] <= 3600]

    if hist:
        prev = hist[0]
        gap = max(ts - prev["ts"], 1.0)
        km_prev = haversine_km(prev["lat"], prev["lon"], txn["lat"], txn["lon"])
        kmh = km_prev / (gap / 3600.0)
        max_24h = max(h["amount"] for h in hist)
    else:
        gap, km_prev, kmh, max_24h = DAY, 0.0, 0.0, None

    km_home = haversine_km(card.home_lat, card.home_lon, txn["lat"], txn["lon"]) if card else 0.0

    return {
        "amount_log": math.log1p(amount),
        "amount_vs_expected": amount / max(typical, 1.0),
        "amount_vs_card_max_24h": amount / max_24h if max_24h else 1.0,
        "mcc_risk": MCC.get(mcc, ("", 0.3, 80))[1],
        "entry_keyed": 1.0 if txn.get("entry_mode") == "manual_keyed" else 0.0,
        "entry_swipe": 1.0 if txn.get("entry_mode") == "swipe" else 0.0,
        "card_txn_10m": float(len(in_10m)),
        "card_txn_1h": float(len(in_1h)),
        "card_small_txn_10m": float(sum(1 for h in in_10m if h["amount"] < SMALL_AMOUNT)),
        "secs_since_prev": min(gap, DAY),
        "km_from_prev": km_prev,
        "kmh_from_prev": min(kmh, 5000.0),
        "km_from_home": km_home,
    }
