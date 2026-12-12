"""Real-time stream scorer: pos.transactions -> features -> MLflow champion -> decision.

Decision policy (milliseconds per event):
  card blocked by an agent       -> DECLINE (this is where proactive blocks pay off)
  score >= decline threshold     -> DECLINE
  score >= review threshold      -> HOLD, published to fraud.review for the Investigator agent
  card on Sentinel watch          -> HOLD when amount >= $100 or score >= review/3 (likely cash-out)
  merchant on Sentinel watchlist -> HOLD when score >= review/3 (tighter scrutiny)
  otherwise                      -> APPROVE

The champion alias is polled every 30s; a newly promoted model is hot-swapped without restart.

Run:  python -m fraud.scorer --bus kafka
"""

from __future__ import annotations

import argparse
import logging
import threading
import time

import pandas as pd

from fraud.bus import consume
from fraud.config import TOPIC_DECISIONS, TOPIC_REVIEW, TOPIC_TRANSACTIONS, get_settings
from fraud.features import FEATURES, compute_features
from fraud.model import champion_version, load_champion
from fraud.store import Store

log = logging.getLogger("scorer")


class ChampionModel:
    def __init__(self, poll_s: float = 30.0):
        self.model, self.version = load_champion()
        self._poll_s, self._last_poll = poll_s, time.time()
        log.info("loaded champion model v%s", self.version)

    def maybe_reload(self) -> None:
        if time.time() - self._last_poll < self._poll_s:
            return
        self._last_poll = time.time()
        v = champion_version()
        if v and v != self.version:
            self.model, self.version = load_champion()
            log.warning("champion changed -> hot-swapped to model v%s", self.version)

    def score(self, feats: dict) -> float:
        return float(self.model.predict_proba(pd.DataFrame([feats])[FEATURES])[0, 1])


def decide(txn: dict, store: Store, champ: ChampionModel) -> dict:
    s = get_settings()
    feats = compute_features(txn, store)
    score = champ.score(feats)

    blocked = store.is_card_blocked(txn["card_id"])
    watch = store.is_merchant_watchlisted(txn["merchant_id"])
    card_watch = store.card_on_watch(txn["card_id"])
    if blocked:
        decision, by, reason = "DECLINE", "rule", f"card blocked by {blocked['by_agent']}: {blocked['reason']}"
    elif score >= s.decline_threshold:
        decision, by, reason = "DECLINE", "model", f"model score {score:.2f} >= {s.decline_threshold}"
    elif score >= s.review_threshold:
        decision, by, reason = "HOLD", "model", f"grey zone score {score:.2f}; sent to investigator"
    elif card_watch and (txn["amount"] >= 100 or score >= s.review_threshold / 3):
        decision, by, reason = "HOLD", "rule", f"card on sentinel watch ({card_watch['reason']}); sent to investigator"
    elif watch and score >= s.review_threshold / 3:
        decision, by, reason = "HOLD", "rule", f"merchant on watchlist, score {score:.2f}; sent to investigator"
    else:
        decision, by, reason = "APPROVE", "model", f"model score {score:.2f}"

    store.insert_txn(txn, score, decision, by, reason, feats)
    return {"txn_id": txn["txn_id"], "card_id": txn["card_id"], "ts": txn["ts"], "amount": txn["amount"],
            "merchant_name": txn.get("merchant_name"), "score": round(score, 4), "decision": decision,
            "decided_by": by, "reason": reason, "model_version": champ.version}


def run(bus, stop: threading.Event) -> None:
    s = get_settings()
    store = Store(s.db_path)
    champ = ChampionModel()
    n = 0
    for _, txn in consume(bus, [TOPIC_TRANSACTIONS], "fraud-scorer", stop):
        champ.maybe_reload()
        out = decide(txn, store, champ)
        if out["decision"] == "HOLD":
            bus.publish(TOPIC_REVIEW, {**out, "txn": {k: v for k, v in txn.items() if not k.startswith("_")}},
                        key=txn["card_id"])
        else:
            bus.publish(TOPIC_DECISIONS, out, key=txn["card_id"])
        n += 1
        if out["decision"] != "APPROVE":
            log.info("%-7s %s card=%s $%.2f %s | %s", out["decision"], txn["txn_id"], txn["card_id"],
                     txn["amount"], txn.get("merchant_name"), out["reason"])
        if n % 500 == 0:
            log.info("scored %d transactions (model v%s)", n, champ.version)


def main() -> None:
    from fraud.bus import make_bus

    p = argparse.ArgumentParser(description="Score POS transactions from Kafka")
    p.add_argument("--bus", default="kafka", choices=["kafka", "memory"])
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    try:
        run(make_bus(args.bus, get_settings().kafka_bootstrap), threading.Event())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
