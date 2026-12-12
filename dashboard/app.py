"""Proactive Fraud Detection - live operations dashboard.

    streamlit run dashboard/app.py

Reads the operational store (data/fraud.db) written by the scorer and agents. The human-approval
queue is the guardrail: bulk card blocks above FRAUD_MAX_AUTO_BLOCK wait here for an analyst.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fraud.config import get_settings  # noqa: E402
from fraud.metrics import summary  # noqa: E402
from fraud.store import Store  # noqa: E402

st.set_page_config(page_title="Proactive Fraud Detection", page_icon="🛡️", layout="wide")

S = get_settings()
# Categorical slots 1-4 of the validated reference palette, fixed order (never cycled).
OUTCOMES = ["Stopped by ML model", "Stopped by Investigator agent", "Prevented by proactive block", "Missed"]
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600"]


@st.cache_resource
def get_store() -> Store:
    return Store(S.db_path)


@st.cache_data(ttl=30)
def model_version() -> str:
    try:
        from fraud.model import champion_version

        return champion_version() or "none"
    except Exception:
        return "unavailable"


store = get_store()

st.title("🛡️ Proactive POS Fraud Detection")
st.caption("Kafka stream → ML scorer (MLflow champion) → Investigator agent (grey zone) · "
           "Sentinel agent (network patterns, acts before cash-out)")


def kpis() -> None:
    m = summary(store)
    prev = m["prevented_before_it_happened"]
    prevented_usd = sum(v["usd"] for v in prev.values())
    prevented_txns = sum(v["txns"] for v in prev.values())
    agent_modes = {c["agent_mode"] for c in m["agent_cases"]}
    c = st.columns(6)
    c[0].metric("Transactions", f"{m['transactions']:,}", f"{m['sim_hours']} sim hours", delta_color="off")
    c[1].metric("Fraud stopped", f"${m['fraud_stopped_usd']:,.0f}", f"{m['fraud_stopped']:,} txns", delta_color="off")
    c[2].metric("Prevented before it happened", f"${prevented_usd:,.0f}",
                f"{prevented_txns} attempts on pre-blocked cards",
                delta_color="off")
    c[3].metric("Catch rate", f"{m['fraud_catch_rate']:.1%}",
                f"{m['fraud_stopped_or_challenged_rate']:.1%} incl. step-up · missed ${m['fraud_missed_usd']:,.0f}",
                delta_color="off", help="Fraud declined outright. Step-ups are shown separately: the demo does "
                "not simulate whether the fraudster fails the challenge.")
    c[4].metric("False declines", f"{m['false_decline_rate']:.2%}",
                f"step-ups {m['legit_step_up_rate']:.2%}", delta_color="off",
                help="Genuine purchases declined, including on cards an agent had blocked.")
    c[5].metric("Champion model", f"v{model_version()}",
                "agents: " + ("/".join(sorted(agent_modes)) or "idle"), delta_color="off")


def outcome_chart() -> None:
    df = pd.DataFrame(store.q("""
        SELECT CAST(ts / 900 AS INTEGER) * 900 AS bucket,
          SUM(label=1 AND decision='DECLINE' AND decided_by='model') AS "Stopped by ML model",
          SUM(label=1 AND decision='DECLINE' AND decided_by='investigator') AS "Stopped by Investigator agent",
          SUM(label=1 AND decision='DECLINE' AND decided_by='rule') AS "Prevented by proactive block",
          SUM(label=1 AND decision='APPROVE') AS "Missed"
        FROM transactions GROUP BY bucket ORDER BY bucket"""))
    if df.empty:
        st.info("Waiting for transactions… start the pipeline with `make demo`.")
        return
    df["time"] = pd.to_datetime(df["bucket"], unit="s")
    long = df.melt(id_vars=["time"], value_vars=OUTCOMES, var_name="outcome", value_name="txns")
    long["order"] = long["outcome"].map({o: i for i, o in enumerate(OUTCOMES)})
    chart = (
        alt.Chart(long)
        .mark_bar(stroke="white", strokeWidth=2, cornerRadius=2)
        .encode(
            x=alt.X("time:T", title="Simulated time (15-min buckets)", axis=alt.Axis(grid=False)),
            y=alt.Y("sum(txns):Q", title="Fraud attempts", axis=alt.Axis(gridOpacity=0.3)),
            color=alt.Color("outcome:N", scale=alt.Scale(domain=OUTCOMES, range=COLORS),
                            legend=alt.Legend(orient="top", title=None)),
            order=alt.Order("order:Q"),
            tooltip=[alt.Tooltip("time:T", title="Bucket start", format="%H:%M"),
                     alt.Tooltip("outcome:N", title="Outcome"), alt.Tooltip("txns:Q", title="Attempts")],
        )
        .properties(height=260)
    )
    st.altair_chart(chart, width="stretch")
    with st.expander("Table view"):
        st.dataframe(df[["time", *OUTCOMES]].tail(40), hide_index=True, width="stretch")


def live_feed() -> None:
    only_flagged = st.toggle("Only non-approved", value=True)
    where = "WHERE decision != 'APPROVE'" if only_flagged else ""
    rows = store.q(f"""SELECT datetime(ts, 'unixepoch') AS sim_time, txn_id, card_id, merchant_name AS merchant,
                              amount, entry_mode, ROUND(score, 3) AS score, decision, decided_by, reason
                       FROM transactions {where} ORDER BY ts DESC LIMIT 60""")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=420)


def _render_steps(steps: list[dict]) -> None:
    for i, step in enumerate(steps, 1):
        kind = step.get("type")
        if kind == "tool":
            st.markdown(f"**{i}. 🔧 `{step['tool']}`** `{json.dumps(step.get('input'))}`")
            st.json(step.get("output"), expanded=False)
        elif kind == "note":
            st.markdown(f"**{i}. 💭** {step['text']}")
        elif kind == "findings":
            st.markdown(f"**{i}. 🔎 Findings from network analytics**")
            st.json(step["findings"], expanded=False)
        elif kind in ("final", "plan"):
            st.markdown(f"**{i}. ✅ {'Verdict' if kind == 'final' else 'Plan'}**")
            st.json(step.get("input"), expanded=False)


def cases(kind: str) -> None:
    rows = store.q("SELECT * FROM cases WHERE kind=? ORDER BY ts DESC LIMIT 25", (kind,))
    if not rows:
        st.info("No cases yet.")
        return
    icon = {"APPROVE": "🟢", "STEP_UP": "🟡", "DECLINE": "🔴"}
    for r in rows:
        title = (f"{icon.get(r['verdict'], '🛰️')} {r['verdict']} · {r['pattern']} · {r['case_id']} · "
                 f"{r['agent_mode']} · {r['latency_ms']} ms")
        with st.expander(title):
            st.markdown(f"**Subject:** `{r['subject']}`  \n**Summary:** {r['summary']}")
            if r["risk"] is not None:
                st.progress(min(max(int(r["risk"]), 0), 100) / 100, text=f"risk {r['risk']}/100")
            acts = store.q("SELECT action, target, status, reason FROM actions WHERE case_id=?", (r["case_id"],))
            if acts:
                st.dataframe(pd.DataFrame(acts), hide_index=True, width="stretch")
            st.markdown("**Agent audit trail**")
            _render_steps(json.loads(r["steps"] or "[]"))


@st.cache_resource
def get_executor():
    """Analyst decisions go through the same executor as the agents: logged and, when Kafka is
    reachable, published to fraud.actions."""
    from fraud.agents.tools import ActionExecutor
    from fraud.bus import KafkaBus

    try:
        bus = KafkaBus(S.kafka_bootstrap)
    except Exception:
        bus = None  # e.g. `make demo-local`: decisions are still recorded in the store
    return ActionExecutor(store, bus)


def approvals() -> None:
    pending = store.q("""SELECT id, datetime(ts, 'unixepoch') AS queued, case_id, action, target, reason
                         FROM actions WHERE status='pending_human_approval' ORDER BY id""")
    st.caption(f"Each agent may auto-block {S.max_auto_block_cards} cards per {S.auto_block_window_s / 60:.0f} "
               "minutes; blocks beyond that budget wait here for an analyst (guardrail). Queued cards are on "
               "watch meanwhile.")
    if not pending:
        st.success("Nothing waiting for approval.")
        return
    by_case: dict[str, list[dict]] = {}
    for p in pending:
        by_case.setdefault(p["case_id"], []).append(p)
    for case_id, acts in by_case.items():
        st.markdown(f"**{case_id}** — {len(acts)} × {acts[0]['action']}: {acts[0]['reason']}  \n"
                    f"`{', '.join(a['target'] for a in acts)}`")
        ids = [a["id"] for a in acts]
        c1, c2, _ = st.columns([1, 1, 6])
        if c1.button("Approve", key=f"ok-{case_id}", type="primary"):
            ex = get_executor()
            ex.approve_pending(ids)
            if ex.bus is not None:
                ex.bus.flush()
            st.rerun()
        if c2.button("Reject", key=f"no-{case_id}"):
            ex = get_executor()
            ex.reject_pending(ids)
            if ex.bus is not None:
                ex.bus.flush()
            st.rerun()


def controls() -> None:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Blocked / watched cards**")
        st.dataframe(pd.DataFrame(store.q(
            "SELECT card_id, status, by_agent, reason, datetime(ts,'unixepoch') AS at FROM card_status "
            "ORDER BY ts DESC LIMIT 100")), hide_index=True, width="stretch")
    with c2:
        st.markdown("**Merchant watchlist**")
        st.dataframe(pd.DataFrame(store.q(
            "SELECT merchant_id, merchant_name, reason, datetime(ts,'unixepoch') AS at FROM merchant_watchlist "
            "ORDER BY ts DESC")), hide_index=True, width="stretch")


refresh = st.sidebar.slider("Auto-refresh (seconds)", 0, 30, 3, help="0 = off")
st.sidebar.markdown(
    f"- Kafka UI: [localhost:8085](http://localhost:8085)\n"
    f"- MLflow: [{S.mlflow_ui_url}]({S.mlflow_ui_url})\n"
    f"- Airflow: [localhost:8080](http://localhost:8080)\n"
    f"- DB: `{S.db_path}`")


@st.fragment(run_every=refresh if refresh else None)
def live() -> None:
    kpis()
    outcome_chart()
    tabs = st.tabs(["📡 Live feed", "🕵️ Investigator cases", "🛰️ Sentinel sweeps", "🙋 Human approval",
                    "🚫 Blocks & watchlist"])
    with tabs[0]:
        live_feed()
    with tabs[1]:
        cases("investigation")
    with tabs[2]:
        cases("sentinel")
    with tabs[3]:
        approvals()
    with tabs[4]:
        controls()
    st.caption(f"Updated {time.strftime('%H:%M:%S')}")


live()
