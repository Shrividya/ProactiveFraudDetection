"""Sentinel agent: proactive, network-level fraud hunting across the whole stream.

The transaction model is card-centric -- it judges one card's behaviour. Fraud crews operate
across many cards. Every sweep the Sentinel:

1. detects candidate patterns with cheap analytics over recent traffic
   * testing ring    -- one terminal where many distinct cards made sub-$5 purchases in minutes.
                         Each probe alone looks like a coffee; together they are a crew validating
                         stolen cards before cashing them out.
   * high-value cluster -- one merchant receiving out-of-pattern, high-value purchases from many
                         different cards (a colluding "fence" merchant).
2. hands the findings to an agent (Claude Haiku, or rules) that investigates with tools and
   decides which are real,
3. acts BEFORE the loss: blocks every tested card so the cash-out is declined, and watchlists
   fence merchants so their future transactions get human/agent scrutiny.

Run live:   python -m fraud.agents.sentinel --bus kafka      (sweeps every N simulated minutes)
One sweep:  python -m fraud.agents.sentinel --once            (ad hoc, e.g. after a demo)
"""

from __future__ import annotations

import argparse
import json
import logging
import threading
import time
import uuid

from fraud.agents.llm import AgentUnavailable, init_tracing, llm_available, run_tool_agent, strict_tool
from fraud.agents.tools import ActionExecutor, FraudTools
from fraud.config import get_settings
from fraud.reference import HIGH_RISK_MCC, MCC, load_reference
from fraud.store import Store

log = logging.getLogger("sentinel")

RING_WINDOW_MIN = 45
RING_MIN_CARDS = 4
HV_WINDOW_H = 6
HV_MIN_CARDS = 4
HV_MULTIPLE = 2.5

SYSTEM_PROMPT = """You are the Sentinel agent in a card issuer's fraud operations. You hunt for
fraud patterns that span many cards, and you act before losses happen.

You receive candidate findings from network analytics:
- testing_ring: one terminal where many distinct cards made sub-$5 purchases within minutes.
  Crews validate stolen cards this way, then cash each one out 15-60 minutes later. If real,
  act now: block_cards for cards with strong probe evidence (keyed-in entry or several probes,
  listed in strong_evidence_cards); watch_cards for the remaining cards (their next sizeable
  purchase is routed to the Investigator) -- some of those may be genuine customers.
- high_value_cluster: one merchant with out-of-pattern, high-value purchases from many different
  cards. If it looks like a colluding merchant, watchlist it so its transactions get extra scrutiny.

Benign explanations exist (a busy coffee kiosk at rush hour; a jewellery store's holiday sale).
Use the tools to check: keyed-in entry, cards from far away, tight timing, elevated model scores,
cards that already show fraud elsewhere. Investigate each finding briefly, then call submit_plan
exactly once. Only block cards that appear in a finding's evidence. Keep each rationale to one or
two sentences."""

TOOLS = [
    strict_tool("get_terminal_activity", "Recent transactions at a terminal (card, amount, entry mode, model score).",
                {"terminal_id": {"type": "string"}, "minutes": {"type": "number"}}),
    strict_tool("get_merchant_risk", "Merchant activity summary over recent hours.",
                {"merchant_id": {"type": "string"}}),
    strict_tool("get_card_recent_activity", "One card's recent transactions, newest first.",
                {"card_id": {"type": "string"}, "hours": {"type": "number"}}),
    strict_tool("submit_plan", "Submit your assessment of every finding and the actions to take. Call once.", {
        "assessments": {"type": "array", "items": {
            "type": "object",
            "properties": {
                "finding_id": {"type": "string"},
                "verdict": {"type": "string", "enum": ["confirmed", "dismissed", "monitor"]},
                "rationale": {"type": "string"},
            },
            "required": ["finding_id", "verdict", "rationale"],
            "additionalProperties": False,
        }},
        "block_cards": {"type": "array", "items": {"type": "string"},
                        "description": "Card IDs to block proactively (must come from finding evidence)."},
        "watch_cards": {"type": "array", "items": {"type": "string"},
                        "description": "Card IDs to put on watch: next sizeable purchase goes to the Investigator."},
        "watchlist_merchants": {"type": "array", "items": {"type": "string"}},
        "summary": {"type": "string"},
    }),
]


# ---------------------------------------------------------------------- detection (analytics)
def detect(store: Store, now_ts: float) -> list[dict]:
    findings: list[dict] = []

    rings = store.q(
        """SELECT terminal_id, merchant_id, merchant_name, COUNT(DISTINCT card_id) AS cards,
                  COUNT(*) AS n, AVG(entry_mode='manual_keyed') AS keyed_share, AVG(score) AS avg_score
           FROM transactions WHERE ts>=? AND ts<=? AND amount<5
           GROUP BY terminal_id HAVING cards>=?""",
        (now_ts - RING_WINDOW_MIN * 60, now_ts, RING_MIN_CARDS),
    )
    for r in rings:
        per_card = store.q(
            """SELECT card_id, COUNT(*) AS probes, MAX(entry_mode='manual_keyed') AS keyed
               FROM transactions WHERE terminal_id=? AND ts>=? AND ts<=? AND amount<5 GROUP BY card_id""",
            (r["terminal_id"], now_ts - RING_WINDOW_MIN * 60, now_ts))
        cards = [c["card_id"] for c in per_card]
        handled = store.handled_cards(cards, include_watch=True)  # incl. queued for / rejected by an analyst
        active = [c for c in cards if c not in handled]
        if len(active) < 2:
            continue  # already handled in an earlier sweep
        strong = [c["card_id"] for c in per_card
                  if c["card_id"] in active and (c["keyed"] or c["probes"] >= 2)]
        findings.append({
            "finding_id": f"ring:{r['terminal_id']}", "type": "testing_ring",
            "terminal_id": r["terminal_id"], "merchant_id": r["merchant_id"], "merchant": r["merchant_name"],
            "distinct_cards": r["cards"], "micro_txns": r["n"], "keyed_share": round(r["keyed_share"], 2),
            "avg_model_score": round(r["avg_score"] or 0, 3), "cards": cards, "unblocked_cards": active,
            "strong_evidence_cards": strong, "other_cards": [c for c in active if c not in strong],
            "window_minutes": RING_WINDOW_MIN,
        })

    ref = load_reference()
    hv_mcc = sorted(HIGH_RISK_MCC)
    hv_rows = store.q(
        f"""SELECT merchant_id, merchant_name, mcc, card_id, amount, score FROM transactions
            WHERE ts>=? AND ts<=? AND mcc IN ({",".join("?" * len(hv_mcc))})""",
        (now_ts - HV_WINDOW_H * 3600, now_ts, *hv_mcc),
    )
    by_merchant: dict[str, list[dict]] = {}
    for r in hv_rows:
        card = ref.cards.get(r["card_id"])
        typical = MCC[r["mcc"]][2] * (card.spend_factor if card else 1.0)
        if r["amount"] >= HV_MULTIPLE * typical:
            by_merchant.setdefault(r["merchant_id"], []).append(r)
    for mid, rows in by_merchant.items():
        cards = sorted({r["card_id"] for r in rows})
        avg_score = sum(r["score"] or 0 for r in rows) / len(rows)
        if len(cards) >= HV_MIN_CARDS and avg_score >= 0.25 and not store.is_merchant_watchlisted(mid):
            findings.append({
                "finding_id": f"hv:{mid}", "type": "high_value_cluster", "merchant_id": mid,
                "merchant": rows[0]["merchant_name"], "high_value_txns": len(rows), "distinct_cards": len(cards),
                "total_usd": round(sum(r["amount"] for r in rows), 2), "avg_model_score": round(avg_score, 3),
                "cards": cards, "window_hours": HV_WINDOW_H,
            })
    return findings


# ---------------------------------------------------------------------- agent
class Sentinel:
    def __init__(self, store: Store, bus=None):
        self.store, self.bus = store, bus
        self.tools = FraudTools(store)
        self.exec = ActionExecutor(store, bus)
        self.use_llm = llm_available()
        if self.use_llm:
            init_tracing()

    def _handlers(self, now_ts: float) -> dict:
        return {
            "get_terminal_activity": lambda a: self.tools.get_terminal_activity(
                a["terminal_id"], now_ts, minutes=min(max(float(a.get("minutes", 60)), 5), 240)),
            "get_merchant_risk": lambda a: self.tools.get_merchant_risk(a["merchant_id"], now_ts),
            "get_card_recent_activity": lambda a: self.tools.get_card_recent_activity(
                a["card_id"], now_ts + 1, hours=min(max(float(a.get("hours", 24)), 0.25), 72)),
        }

    def _rules(self, findings: list[dict]) -> dict:
        plan = {"assessments": [], "block_cards": [], "watch_cards": [], "watchlist_merchants": [], "summary": ""}
        for f in findings:
            if f["type"] == "testing_ring":
                real = f["distinct_cards"] >= 5 or f["keyed_share"] >= 0.3 or f["avg_model_score"] >= 0.2
                if real:
                    plan["block_cards"] += f["strong_evidence_cards"]
                    plan["watch_cards"] += f["other_cards"]
                plan["assessments"].append({
                    "finding_id": f["finding_id"], "verdict": "confirmed" if real else "monitor",
                    "rationale": f"{f['distinct_cards']} cards made {f['micro_txns']} micro-purchases at "
                                 f"{f['merchant']} in {f['window_minutes']} min ({f['keyed_share']:.0%} keyed)."})
            else:
                plan["watchlist_merchants"].append(f["merchant_id"])
                plan["assessments"].append({
                    "finding_id": f["finding_id"], "verdict": "confirmed",
                    "rationale": f"{f['distinct_cards']} different cards spent ${f['total_usd']:,.0f} at "
                                 f"{HV_MULTIPLE}x+ their normal ticket at {f['merchant']} in {f['window_hours']}h."})
        plan["summary"] = (f"{len(findings)} findings; blocking {len(plan['block_cards'])} cards, watching "
                           f"{len(plan['watch_cards'])}, watchlisting {len(plan['watchlist_merchants'])} merchants.")
        return plan

    def sweep(self, now_ts: float | None = None) -> dict | None:
        now_ts = now_ts or self.store.latest_ts()
        if not now_ts:
            return None
        findings = detect(self.store, now_ts)
        if not findings:
            return None
        if not self.use_llm:
            return self._act(findings, now_ts)
        import mlflow
        from mlflow.entities import SpanType

        return mlflow.trace(name="sentinel_sweep", span_type=SpanType.AGENT)(self._act)(findings, now_ts)

    def _act(self, findings: list[dict], now_ts: float) -> dict:
        case_id = f"SEN-{uuid.uuid4().hex[:10]}"
        t0, mode, steps = time.time(), "rules", []
        brief = "Findings from the latest sweep:\n" + json.dumps(
            [{k: v for k, v in f.items() if k != "cards"} for f in findings], indent=2)
        if self.use_llm:
            try:
                plan, steps = run_tool_agent(SYSTEM_PROMPT, brief, TOOLS, self._handlers(now_ts), "submit_plan")
                mode = "llm"
            except AgentUnavailable as exc:
                log.warning("LLM unavailable for sweep (%s) -> rules fallback", exc)
                plan = self._rules(findings)
                steps = [{"type": "note", "text": f"LLM fallback: {exc}"}]
        else:
            plan = self._rules(findings)
        steps.insert(0, {"type": "findings", "findings": findings})

        allowed_cards = {c for f in findings if f["type"] == "testing_ring" for c in f["unblocked_cards"]}
        allowed_merchants = {f["merchant_id"] for f in findings}
        result = self.exec.block_cards(plan.get("block_cards", []), allowed_cards,
                                       "sentinel: card seen in a card-testing ring", case_id, "sentinel")
        # cards queued for an analyst are watched meanwhile, so their cash-out still goes to the Investigator
        watched_cards = self.exec.watch_cards(
            [c for c in [*plan.get("watch_cards", []), *result["pending_approval"]] if c not in result["blocked"]],
            allowed_cards, "seen in a card-testing ring", case_id, "sentinel")
        watched = [m for m in plan.get("watchlist_merchants", [])
                   if self.exec.watchlist_merchant(m, allowed_merchants,
                                                   "sentinel: cluster of high-value purchases from many cards",
                                                   case_id, "sentinel")]
        confirmed = sum(a["verdict"] == "confirmed" for a in plan.get("assessments", []))
        self.store.save_case({
            "case_id": case_id, "kind": "sentinel", "subject": ", ".join(f["finding_id"] for f in findings),
            "agent_mode": mode, "verdict": f"{confirmed}/{len(findings)} confirmed",
            "risk": None, "pattern": ",".join(sorted({f["type"] for f in findings})),
            "summary": plan.get("summary", ""), "steps": steps + [{"type": "plan", "input": plan, "result": result}],
            "latency_ms": int((time.time() - t0) * 1000),
        })
        log.warning("[%s] %s sweep: %d findings, blocked %d cards proactively, watching %d, %d pending approval, "
                    "watchlisted %s | %s", mode, case_id, len(findings), len(result["blocked"]), len(watched_cards),
                    len(result["pending_approval"]), watched, plan.get("summary", ""))
        return {"case_id": case_id, "findings": len(findings), **result, "watched_cards": watched_cards,
                "watchlisted": watched}


def run(bus, stop: threading.Event, poll_s: float = 2.0) -> None:
    """Live mode: sweep every `sentinel_every_sim_min` minutes of simulated (event) time."""
    s = get_settings()
    sentinel = Sentinel(Store(s.db_path), bus)
    last_sweep = None
    log.info("sentinel running every %.0f simulated minutes (mode=%s)", s.sentinel_every_sim_min,
             "llm" if sentinel.use_llm else "rules")
    while not stop.is_set():
        now_ts = sentinel.store.latest_ts()
        if now_ts and (last_sweep is None or now_ts - last_sweep >= s.sentinel_every_sim_min * 60):
            last_sweep = now_ts
            try:
                sentinel.sweep(now_ts)
            except Exception:
                log.exception("sweep failed")
        stop.wait(poll_s)


def main() -> None:
    from fraud.bus import make_bus

    p = argparse.ArgumentParser(description="Sentinel agent: proactive network-level fraud hunting")
    p.add_argument("--bus", default="kafka", choices=["kafka", "memory"])
    p.add_argument("--once", action="store_true", help="run a single sweep and exit")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    bus = make_bus(args.bus, get_settings().kafka_bootstrap)
    if args.once:
        print(json.dumps(Sentinel(Store(get_settings().db_path), bus).sweep(), indent=2, default=str))
        bus.flush()
        return
    try:
        run(bus, threading.Event())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
