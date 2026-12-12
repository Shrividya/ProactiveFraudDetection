"""Investigator agent: resolves grey-zone (HOLD) transactions in real time.

Consumes fraud.review, investigates with tools, and returns APPROVE / DECLINE / STEP_UP plus
optional actions. "Proactive" here means it does not stop at the single transaction: when it
finds a compromised card it blocks it, so the fraudster's NEXT attempts (cash-out, follow-on
purchases) are declined instantly by the scorer.

Run:  python -m fraud.agents.investigator --bus kafka
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from fraud.agents.llm import AgentUnavailable, init_tracing, llm_available, run_tool_agent, strict_tool
from fraud.agents.tools import ActionExecutor, FraudTools
from fraud.config import TOPIC_DECISIONS, TOPIC_REVIEW, get_settings
from fraud.reference import MCC
from fraud.store import Store

log = logging.getLogger("investigator")

PATTERNS = ["card_testing", "impossible_travel", "unusual_high_value", "other", "none"]

SYSTEM_PROMPT = """You are the Investigator agent in a card issuer's real-time fraud operations.
A POS card transaction is on HOLD because the ML model scored it in the uncertain band. The
cardholder is waiting at the till, so be decisive: typically 2-4 tool calls, then a verdict.

Decide one of:
- APPROVE: activity is consistent with the genuine cardholder.
- STEP_UP: plausible but unusual; ask the cardholder to confirm in their banking app. Prefer
  this over DECLINE for out-of-pattern spending with no hard fraud evidence.
- DECLINE: clear evidence of compromise.

Evidence that matters:
- Card testing: several tiny (under $5) purchases within minutes, often keyed-in, frequently
  followed by a large cash-out (gift cards, electronics).
- Impossible travel: the card was used somewhere the cardholder could not have reached in the
  time since their previous purchase (check_geo_velocity physically_feasible=false).
- Unusual high value: far above the cardholder's normal spend at a high-risk merchant type;
  stronger if the merchant shows many high-value purchases from different cards.
Legitimate look-alikes exist: coffee/parking micro-payments, travellers who flew, genuine
splurges, keyed entry after a chip failure. Weigh evidence; do not decline on a single weak signal.

If get_card_profile shows status "watch", the Sentinel saw this card in a card-testing ring:
a sizeable purchase on it is very likely the cash-out, so DECLINE and block unless the purchase
clearly matches the cardholder's normal pattern.

Proactive actions: set block_card=true when the card itself is compromised (testing, clone,
impossible travel) so the fraudster's next attempts fail; set notify_cardholder=true whenever you
DECLINE or STEP_UP. Finish by calling submit_verdict exactly once. Keep the rationale to at most
three sentences that cite the evidence."""

TOOLS = [
    strict_tool("get_card_profile",
                "Cardholder profile: home city, step-up capability, card status and 30-day spend history.",
                {"card_id": {"type": "string"}}),
    strict_tool("get_card_recent_activity",
                "Card's transactions before the held one, newest first (minutes_before, amount, merchant, "
                "city, entry mode, decision).",
                {"card_id": {"type": "string"}, "hours": {"type": "number", "description": "Look-back window, e.g. 1 or 24"}}),
    strict_tool("check_geo_velocity",
                "Distance, elapsed time and implied travel speed between the held transaction and the same "
                "card's previous transaction.",
                {}),
    strict_tool("get_merchant_risk",
                "Merchant activity over recent hours: high-value purchases from distinct cards, micro-payment "
                "share, decline/hold rate, watchlist status.",
                {"merchant_id": {"type": "string"}}),
    strict_tool("submit_verdict", "Submit the final decision for the held transaction. Call exactly once.", {
        "decision": {"type": "string", "enum": ["APPROVE", "STEP_UP", "DECLINE"]},
        "risk_score": {"type": "integer", "description": "0-100"},
        "fraud_pattern": {"type": "string", "enum": PATTERNS},
        "block_card": {"type": "boolean"},
        "notify_cardholder": {"type": "boolean"},
        "rationale": {"type": "string"},
    }),
]


def _brief(review: dict) -> str:
    t = review["txn"]
    return (
        "Held transaction:\n" + json.dumps({
            "txn_id": t["txn_id"], "card_id": t["card_id"], "amount_usd": t["amount"],
            "merchant": t.get("merchant_name"), "merchant_id": t["merchant_id"],
            "merchant_type": MCC.get(t["mcc"], (t["mcc"],))[0], "city": t.get("city"),
            "entry_mode": t.get("entry_mode"), "model_score": review["score"],
            "hold_reason": review["reason"],
        }, indent=2)
    )


class Investigator:
    def __init__(self, store: Store, bus=None):
        self.store, self.bus = store, bus
        self.tools = FraudTools(store)
        self.exec = ActionExecutor(store, bus)
        self.use_llm = llm_available()
        if self.use_llm:
            init_tracing()
        log.info("investigator ready (mode=%s, model=%s)", "llm" if self.use_llm else "rules",
                 get_settings().agent_model if self.use_llm else "-")

    # ------------------------------------------------------------------ tool handlers
    def _handlers(self, txn: dict) -> dict:
        ts = txn["ts"]
        return {
            "get_card_profile": lambda a: self.tools.get_card_profile(a["card_id"], ts),
            "get_card_recent_activity": lambda a: self.tools.get_card_recent_activity(
                a["card_id"], ts, hours=min(max(float(a.get("hours", 24)), 0.25), 72)),
            "check_geo_velocity": lambda a: self.tools.check_geo_velocity(txn),
            "get_merchant_risk": lambda a: self.tools.get_merchant_risk(a["merchant_id"], ts),
        }

    # ------------------------------------------------------------------ rules fallback
    def _rules(self, review: dict) -> tuple[dict, list[dict]]:
        txn, h = review["txn"], self._handlers(review["txn"])
        steps = []

        def call(name, args):
            out = h[name](args)
            steps.append({"type": "tool", "tool": name, "input": args, "output": out})
            return out

        geo = call("check_geo_velocity", {})
        recent = call("get_card_recent_activity", {"card_id": txn["card_id"], "hours": 1})
        profile = call("get_card_profile", {"card_id": txn["card_id"]})
        small_10m = [r for r in recent["transactions"] if r["amount"] < 5 and r["minutes_before"] <= 10]
        median = profile["history_30d"]["median_amount"] or MCC.get(txn["mcc"], ("", 0, 80))[2]

        if profile["status"] == "watch" and (txn["amount"] >= 1.5 * median or txn["mcc"] in ("6051", "5732")):
            v = ("DECLINE", 88, "card_testing",  True,
                 f"Card was seen in a card-testing ring; ${txn['amount']:.0f} looks like the cash-out.")
        elif geo.get("physically_feasible") is False:
            v = ("DECLINE", 92, "impossible_travel", True,
                 f"{geo['distance_km']} km in {geo['minutes_between']} min ({geo['implied_speed_kmh']} km/h) is not feasible.")
        elif len(small_10m) >= 2 or (txn["amount"] < 5 and txn.get("entry_mode") == "manual_keyed" and small_10m):
            v = ("DECLINE", 85, "card_testing", True,
                 f"{len(small_10m)} sub-$5 purchases in the last 10 minutes indicates card testing.")
        elif txn["amount"] >= 4 * median and MCC.get(txn["mcc"], ("", 0))[1] >= 0.5:
            merch = call("get_merchant_risk", {"merchant_id": txn["merchant_id"]})
            if merch.get("high_value_distinct_cards", 0) >= 4 or merch.get("on_watchlist"):
                v = ("DECLINE", 80, "unusual_high_value", True,
                     f"${txn['amount']:.0f} is {txn['amount'] / median:.1f}x normal spend at a merchant with "
                     f"{merch.get('high_value_distinct_cards')} high-value cards recently.")
            else:
                v = ("STEP_UP", 60, "unusual_high_value", False,
                     f"${txn['amount']:.0f} is {txn['amount'] / median:.1f}x normal spend; confirm with cardholder.")
        elif review["score"] >= 0.6:
            v = ("STEP_UP", 55, "other", False, f"Model score {review['score']:.2f} with no decisive evidence.")
        else:
            v = ("APPROVE", 25, "none", False, "No corroborating fraud evidence.")
        decision, risk, pattern, block, rationale = v
        verdict = {"decision": decision, "risk_score": risk, "fraud_pattern": pattern, "block_card": block,
                   "notify_cardholder": decision != "APPROVE", "rationale": rationale}
        return verdict, steps

    # ------------------------------------------------------------------ main entry
    def investigate(self, review: dict) -> dict | None:
        if not self.use_llm:
            return self._investigate(review)
        import mlflow
        from mlflow.entities import SpanType

        return mlflow.trace(name="investigator", span_type=SpanType.AGENT)(self._investigate)(review)

    def _investigate(self, review: dict) -> dict | None:
        txn = review["txn"]
        current = self.store.get_txn(txn["txn_id"])
        if current and current["decided_by"] == "investigator":
            return None  # replayed after a restart (at-least-once delivery): already resolved
        case_id = f"INV-{uuid.uuid4().hex[:10]}"
        t0 = time.time()
        mode = "rules"
        if self.use_llm:
            try:
                verdict, steps = run_tool_agent(SYSTEM_PROMPT, _brief(review), TOOLS,
                                                self._handlers(txn), "submit_verdict")
                mode = "llm"
            except AgentUnavailable as exc:
                log.warning("LLM unavailable for %s (%s) -> rules fallback", txn["txn_id"], exc)
                verdict, steps = self._rules(review)
                steps.insert(0, {"type": "note", "text": f"LLM fallback: {exc}"})
        else:
            verdict, steps = self._rules(review)
        latency = int((time.time() - t0) * 1000)

        decision = verdict["decision"]
        self.store.update_decision(txn["txn_id"], decision, "investigator", verdict["rationale"])
        if verdict.get("block_card") and decision == "DECLINE":
            self.exec.block_card(txn["card_id"], f"{verdict['fraud_pattern']}: {verdict['rationale']}",
                                 case_id, "investigator")
        if verdict.get("notify_cardholder"):
            self.exec.notify_cardholder(txn["card_id"], f"{decision}: {verdict['rationale']}", case_id, "investigator")

        self.store.save_case({"case_id": case_id, "kind": "investigation", "subject": txn["txn_id"],
                              "agent_mode": mode, "verdict": decision, "risk": verdict["risk_score"],
                              "pattern": verdict["fraud_pattern"], "summary": verdict["rationale"],
                              "steps": steps, "latency_ms": latency})
        out = {**{k: v for k, v in review.items() if k != "txn"}, "decision": decision,
               "decided_by": f"investigator/{mode}", "reason": verdict["rationale"], "case_id": case_id}
        if self.bus is not None:
            self.bus.publish(TOPIC_DECISIONS, out, key=txn["card_id"])
        log.info("[%s] %s %s card=%s $%.2f -> %s (%s, risk %s) %dms | %s", mode, case_id, txn["txn_id"],
                 txn["card_id"], txn["amount"], decision, verdict["fraud_pattern"], verdict["risk_score"],
                 latency, verdict["rationale"])
        return out


def run(bus, stop: threading.Event) -> None:
    """Each polled batch is fanned out across worker threads, one task per card so a card's
    reviews stay in order, and committed only after every investigation in it has finished."""
    s = get_settings()
    inv = Investigator(Store(s.db_path), bus)
    with ThreadPoolExecutor(max_workers=s.investigator_workers) as pool:
        # small batches: an LLM investigation takes seconds and the batch must finish well
        # inside Kafka's max_poll_interval
        for batch in bus.consume_batches([TOPIC_REVIEW], "fraud-investigator", stop,
                                         max_records=4 * s.investigator_workers):
            by_card: dict[str, list[dict]] = defaultdict(list)
            for _, review in batch:
                by_card[review["card_id"]].append(review)
            for f in [pool.submit(_investigate_card, inv, reviews) for reviews in by_card.values()]:
                f.result()


def _investigate_card(inv: Investigator, reviews: list[dict]) -> None:
    for review in reviews:
        try:
            inv.investigate(review)
        except Exception:
            log.exception("investigation failed for %s", review.get("txn_id"))


def main() -> None:
    from fraud.bus import make_bus

    p = argparse.ArgumentParser(description="Investigator agent: resolve held transactions")
    p.add_argument("--bus", default="kafka", choices=["kafka", "memory"])
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    try:
        run(make_bus(args.bus, get_settings().kafka_bootstrap), threading.Event())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
