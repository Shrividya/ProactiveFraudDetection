"""Business metrics shared by the CLI report and the Streamlit dashboard.

Ground-truth labels come from the simulator (in production: chargebacks and confirmed disputes).
"""

from __future__ import annotations

from fraud.store import Store

BLOCKERS = ("sentinel", "investigator", "analyst")


def _block_precision(store: Store) -> dict:
    rows = store.q("""SELECT by_agent, status, COUNT(*) AS n,
                             SUM(EXISTS(SELECT 1 FROM transactions t WHERE t.card_id=c.card_id AND t.label=1)) AS compromised
                      FROM card_status c GROUP BY by_agent, status""")
    return {f"{r['by_agent']}/{r['status']}": {"cards": r["n"], "truly_compromised": r["compromised"]} for r in rows}


def summary(store: Store) -> dict:
    tx = store.q("""
        SELECT COUNT(*) AS n,
               SUM(label=1) AS fraud_n,
               SUM(CASE WHEN label=1 THEN amount ELSE 0 END) AS fraud_usd,
               SUM(decision='APPROVE') AS approved,
               SUM(decision='DECLINE') AS declined,
               SUM(decision='HOLD') AS holding,
               SUM(decision='STEP_UP') AS step_up,
               SUM(label=1 AND decision='DECLINE') AS fraud_stopped,
               SUM(CASE WHEN label=1 AND decision='DECLINE' THEN amount ELSE 0 END) AS fraud_stopped_usd,
               SUM(label=1 AND decision='STEP_UP') AS fraud_challenged,
               SUM(label=1 AND decision='APPROVE') AS fraud_missed,
               SUM(CASE WHEN label=1 AND decision='APPROVE' THEN amount ELSE 0 END) AS fraud_missed_usd,
               SUM(label=0 AND decision='DECLINE' AND decided_by!='rule') AS false_declines,
               SUM(label=0 AND decision='DECLINE' AND decided_by='rule') AS blocked_card_genuine_use,
               SUM(label=0 AND decision='STEP_UP') AS legit_step_ups,
               SUM(label=0) AS legit_n,
               MIN(ts) AS t0, MAX(ts) AS t1
        FROM transactions""")[0]
    by = {r["decided_by"]: r for r in store.q("""
        SELECT decided_by, SUM(label=1 AND decision='DECLINE') AS fraud_stopped,
               SUM(CASE WHEN label=1 AND decision='DECLINE' THEN amount ELSE 0 END) AS usd
        FROM transactions GROUP BY decided_by""")}
    # credit the agent (or analyst) that actually blocked the card, not a guess from the reason text
    prevented = {r["agent"]: r for r in store.q("""
        SELECT c.by_agent AS agent, COUNT(*) AS n, SUM(t.amount) AS usd
        FROM transactions t JOIN card_status c ON c.card_id = t.card_id AND c.status = 'blocked'
        WHERE t.decided_by='rule' AND t.reason LIKE 'card blocked by%' AND t.label=1
        GROUP BY c.by_agent""")}
    cases = store.q("""SELECT kind, agent_mode, COUNT(*) AS n, AVG(latency_ms) AS avg_ms
                       FROM cases GROUP BY kind, agent_mode""")
    actions = store.q("SELECT action, status, COUNT(*) AS n FROM actions GROUP BY action, status")

    def g(k):
        return tx.get(k) or 0

    return {
        "transactions": g("n"),
        "sim_hours": round(((tx["t1"] or 0) - (tx["t0"] or 0)) / 3600, 2),
        "decisions": {"approve": g("approved"), "decline": g("declined"), "step_up": g("step_up"),
                      "hold": g("holding")},
        "fraud_attempts": g("fraud_n"),
        "fraud_attempts_usd": round(g("fraud_usd"), 2),
        "fraud_stopped": g("fraud_stopped"),
        "fraud_stopped_usd": round(g("fraud_stopped_usd"), 2),
        "fraud_challenged_step_up": g("fraud_challenged"),
        "fraud_missed": g("fraud_missed"),
        "fraud_missed_usd": round(g("fraud_missed_usd"), 2),
        "stopped_by": {
            "model": by.get("model", {}).get("fraud_stopped") or 0,
            "investigator_agent": by.get("investigator", {}).get("fraud_stopped") or 0,
            "proactive_block": by.get("rule", {}).get("fraud_stopped") or 0,
        },
        "prevented_before_it_happened": {
            a: {"txns": prevented.get(a, {}).get("n") or 0, "usd": round(prevented.get(a, {}).get("usd") or 0, 2)}
            for a in BLOCKERS
        },
        # every genuine purchase we declined, including on cards an agent had blocked
        "false_decline_rate": round((g("false_declines") + g("blocked_card_genuine_use")) / max(g("legit_n"), 1), 5),
        "false_decline_rate_model_agent": round(g("false_declines") / max(g("legit_n"), 1), 5),
        "blocked_card_genuine_use": g("blocked_card_genuine_use"),
        "card_block_precision": _block_precision(store),
        "legit_step_up_rate": round(g("legit_step_ups") / max(g("legit_n"), 1), 5),
        # declined outright; a step-up only counts as stopped once the cardholder fails it, which
        # the demo does not simulate, so it is reported separately
        "fraud_catch_rate": round(g("fraud_stopped") / max(g("fraud_n"), 1), 4),
        "fraud_stopped_or_challenged_rate": round((g("fraud_stopped") + g("fraud_challenged")) / max(g("fraud_n"), 1), 4),
        "agent_cases": [{**c, "avg_ms": round(c["avg_ms"] or 0)} for c in cases],
        "actions": actions,
    }
