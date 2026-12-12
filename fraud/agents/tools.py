"""Tools the agents use to investigate, and the guarded executor for the actions they choose.

Design rules
------------
* Read tools return compact JSON-able dicts, never ground-truth labels and never cardholder PII
  (no names) -- only pseudonymous IDs leave the bank's boundary to the LLM.
* Agents do not write to the database directly. They return a verdict/plan; `ActionExecutor`
  validates it (IDs must come from the case's evidence, bulk blocks beyond a rolling per-agent
  budget go to a human approval queue) and only then mutates state and publishes to `fraud.actions`.
"""

from __future__ import annotations

import statistics
import time

from fraud.config import TOPIC_ACTIONS, get_settings
from fraud.reference import MCC, haversine_km, load_reference
from fraud.store import Store


def _mcc_name(mcc: str) -> str:
    return MCC.get(mcc, (mcc,))[0]


def _rel_min(ts: float, ref_ts: float) -> float:
    return round((ref_ts - ts) / 60.0, 1)


class FraudTools:
    """Read-only investigation tools over the operational store."""

    def __init__(self, store: Store):
        self.store = store
        self.ref = load_reference()

    # ------------------------------------------------------------------ card
    def get_card_profile(self, card_id: str, as_of_ts: float) -> dict:
        card = self.ref.cards.get(card_id)
        if not card:
            return {"error": f"unknown card {card_id}"}
        hist = self.store.q("SELECT amount, city, mcc FROM transactions WHERE card_id=? AND ts<? AND ts>=?",
                            (card_id, as_of_ts, as_of_ts - 30 * 86400))
        amounts = [h["amount"] for h in hist]
        blocked = self.store.is_card_blocked(card_id)
        return {
            "card_id": card_id,
            "home_city": card.home_city,
            "status": "blocked" if blocked else ("watch" if self.store.card_on_watch(card_id) else "active"),
            "watch_reason": (self.store.card_on_watch(card_id) or {}).get("reason"),
            "can_step_up_via_app": card.phone_verified,
            "typical_ticket_multiplier": card.spend_factor,
            "history_30d": {
                "txn_count": len(hist),
                "median_amount": round(statistics.median(amounts), 2) if amounts else None,
                "max_amount": round(max(amounts), 2) if amounts else None,
                "cities_seen": sorted({h["city"] for h in hist}),
                "merchant_types_seen": sorted({_mcc_name(h["mcc"]) for h in hist}),
            },
        }

    def get_card_recent_activity(self, card_id: str, as_of_ts: float, hours: float = 24, limit: int = 15) -> dict:
        rows = self.store.q(
            """SELECT ts, amount, merchant_name, mcc, city, entry_mode, decision FROM transactions
               WHERE card_id=? AND ts<? AND ts>=? ORDER BY ts DESC LIMIT ?""",
            (card_id, as_of_ts, as_of_ts - hours * 3600, limit),
        )
        return {
            "card_id": card_id,
            "window_hours": hours,
            "transactions": [
                {"minutes_before": _rel_min(r["ts"], as_of_ts), "amount": r["amount"],
                 "merchant": r["merchant_name"], "merchant_type": _mcc_name(r["mcc"]), "city": r["city"],
                 "entry_mode": r["entry_mode"], "decision": r["decision"]}
                for r in rows
            ],
        }

    def check_geo_velocity(self, txn: dict) -> dict:
        """Always about the held transaction's own card: the previous purchase vs this one."""
        card_id = txn["card_id"]
        prev = self.store.q(
            "SELECT ts, lat, lon, city FROM transactions WHERE card_id=? AND ts<? ORDER BY ts DESC LIMIT 1",
            (card_id, txn["ts"]),
        )
        if not prev:
            return {"card_id": card_id, "previous_transaction": None, "note": "no prior transaction on file"}
        p = prev[0]
        km = haversine_km(p["lat"], p["lon"], txn["lat"], txn["lon"])
        minutes = max((txn["ts"] - p["ts"]) / 60.0, 0.1)
        kmh = km / (minutes / 60.0)
        return {
            "card_id": card_id,
            "previous_city": p["city"],
            "current_city": txn["city"],
            "distance_km": round(km, 1),
            "minutes_between": round(minutes, 1),
            "implied_speed_kmh": round(kmh, 1),
            "physically_feasible": kmh < 900,  # faster than a commercial flight is not
        }

    # ------------------------------------------------------------------ merchant / terminal
    def get_merchant_risk(self, merchant_id: str, as_of_ts: float, hours: float = 6) -> dict:
        rows = self.store.q(
            """SELECT card_id, amount, mcc, decision, score FROM transactions
               WHERE merchant_id=? AND ts<=? AND ts>=?""",
            (merchant_id, as_of_ts, as_of_ts - hours * 3600),
        )
        if not rows:
            return {"merchant_id": merchant_id, "window_hours": hours, "txn_count": 0,
                    "on_watchlist": self.store.is_merchant_watchlisted(merchant_id)}
        typical = MCC.get(rows[0]["mcc"], ("", 0, 80))[2]
        high = [r for r in rows if r["amount"] >= 2.5 * typical]
        return {
            "merchant_id": merchant_id,
            "merchant_type": _mcc_name(rows[0]["mcc"]),
            "on_watchlist": self.store.is_merchant_watchlisted(merchant_id),
            "window_hours": hours,
            "txn_count": len(rows),
            "distinct_cards": len({r["card_id"] for r in rows}),
            "high_value_txns": len(high),
            "high_value_distinct_cards": len({r["card_id"] for r in high}),
            "share_sub_5_usd": round(sum(r["amount"] < 5 for r in rows) / len(rows), 3),
            "decline_or_hold_rate": round(sum(r["decision"] in ("DECLINE", "HOLD") for r in rows) / len(rows), 3),
            "avg_model_score": round(statistics.mean(r["score"] or 0 for r in rows), 3),
        }

    def get_terminal_activity(self, terminal_id: str, as_of_ts: float, minutes: float = 60, limit: int = 40) -> dict:
        rows = self.store.q(
            """SELECT ts, card_id, amount, entry_mode, decision, score FROM transactions
               WHERE terminal_id=? AND ts<=? AND ts>=? ORDER BY ts DESC LIMIT ?""",
            (terminal_id, as_of_ts, as_of_ts - minutes * 60, limit),
        )
        t = self.ref.terminals.get(terminal_id)
        return {
            "terminal_id": terminal_id,
            "merchant": t.merchant_name if t else None,
            "merchant_type": _mcc_name(t.mcc) if t else None,
            "window_minutes": minutes,
            "transactions": [
                {"minutes_ago": _rel_min(r["ts"], as_of_ts), "card_id": r["card_id"], "amount": r["amount"],
                 "entry_mode": r["entry_mode"], "decision": r["decision"], "model_score": round(r["score"] or 0, 3)}
                for r in rows
            ],
        }


class ActionExecutor:
    """Applies agent decisions with guardrails and an audit trail."""

    def __init__(self, store: Store, bus=None):
        self.store, self.bus = store, bus
        self.s = get_settings()

    def _emit(self, case_id: str, action: str, target: str, reason: str, status: str, agent: str) -> None:
        self.store.log_action(case_id, action, target, reason, status)
        self._publish(case_id, action, target, reason, status, agent)

    def _publish(self, case_id: str, action: str, target: str, reason: str, status: str, agent: str) -> None:
        if self.bus is not None:
            self.bus.publish(TOPIC_ACTIONS, {"ts": time.time(), "case_id": case_id, "agent": agent,
                                             "action": action, "target": target, "reason": reason,
                                             "status": status}, key=target)

    def block_card(self, card_id: str, reason: str, case_id: str, agent: str) -> bool:
        """Single-card block tied to one investigated transaction: not a bulk action, no budget."""
        if self.store.block_card(card_id, reason, agent, case_id):
            self._emit(case_id, "block_card", card_id, reason, "done", agent)
            return True
        return False

    def block_cards(self, card_ids: list[str], allowed: set[str], reason: str, case_id: str, agent: str) -> dict:
        """Bulk block with guardrails: IDs must come from the case evidence, and each agent has a
        rolling budget of automatic blocks. Cards beyond the budget wait for an analyst."""
        valid = [c for c in dict.fromkeys(card_ids) if c in allowed]
        rejected = [c for c in dict.fromkeys(card_ids) if c not in allowed]
        for c in rejected:  # an agent may only act on cards that are in its evidence
            self._emit(case_id, "rejected_block_card", c, "card not in case evidence", "rejected", agent)
        handled = self.store.handled_cards(valid, include_watch=False)
        todo = [c for c in valid if c not in handled]
        used = self.store.auto_blocks_since(agent, time.time() - self.s.auto_block_window_s)
        budget = max(self.s.max_auto_block_cards - used, 0)
        now, later = todo[:budget], todo[budget:]
        for c in now:
            self.store.block_card(c, reason, agent, case_id)
            self._emit(case_id, "block_card", c, reason, "done", agent)
        for c in later:
            self._emit(case_id, "block_card", c, reason, "pending_human_approval", agent)
        return {"blocked": now, "pending_approval": later, "rejected": rejected}

    def approve_pending(self, action_ids: list[int], analyst: str = "analyst") -> list[str]:
        """Analyst approves queued blocks: apply them and publish the decision."""
        done = []
        for a in self._pending(action_ids):
            self.store.block_card(a["target"], a["reason"], analyst, a["case_id"])
            self.store.x("UPDATE actions SET status='approved_by_analyst' WHERE id=?", (a["id"],))
            self._publish(a["case_id"], "block_card", a["target"], a["reason"], "approved_by_analyst", analyst)
            done.append(a["target"])
        return done

    def reject_pending(self, action_ids: list[int], analyst: str = "analyst") -> list[str]:
        done = []
        for a in self._pending(action_ids):
            self.store.x("UPDATE actions SET status='rejected_by_analyst' WHERE id=?", (a["id"],))
            self._publish(a["case_id"], "block_card", a["target"], a["reason"], "rejected_by_analyst", analyst)
            done.append(a["target"])
        return done

    def _pending(self, action_ids: list[int]) -> list[dict]:
        if not action_ids:
            return []
        return self.store.q(f"SELECT * FROM actions WHERE status='pending_human_approval' "
                            f"AND id IN ({','.join('?' * len(action_ids))})", list(action_ids))

    def watch_cards(self, card_ids: list[str], allowed: set[str], reason: str, case_id: str, agent: str) -> list[str]:
        done = []
        for c in dict.fromkeys(card_ids):
            if c in allowed and self.store.watch_card(c, reason, agent, case_id):
                self._emit(case_id, "watch_card", c, reason, "done", agent)
                done.append(c)
        return done

    def watchlist_merchant(self, merchant_id: str, allowed: set[str], reason: str, case_id: str, agent: str) -> bool:
        if merchant_id not in allowed:
            self._emit(case_id, "rejected_watchlist", merchant_id, "merchant not in case evidence", "rejected", agent)
            return False
        name = next((t.merchant_name for t in load_reference().terminals.values()
                     if t.merchant_id == merchant_id), merchant_id)
        if self.store.watchlist_merchant(merchant_id, name, reason, case_id):
            self._emit(case_id, "watchlist_merchant", merchant_id, reason, "done", agent)
            return True
        return False

    def notify_cardholder(self, card_id: str, reason: str, case_id: str, agent: str) -> None:
        self._emit(case_id, "notify_cardholder", card_id, reason, "done", agent)
