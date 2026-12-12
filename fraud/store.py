"""Operational state: scored transactions, card / merchant status, agent cases and actions.

SQLite in WAL mode keeps the demo dependency-free while allowing the scorer, the agents, the
Airflow tasks and the dashboard to read and write concurrently from separate processes.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS transactions (
    txn_id TEXT PRIMARY KEY,
    ts REAL NOT NULL,
    card_id TEXT NOT NULL,
    terminal_id TEXT NOT NULL,
    merchant_id TEXT NOT NULL,
    merchant_name TEXT,
    mcc TEXT,
    amount REAL,
    city TEXT,
    lat REAL,
    lon REAL,
    entry_mode TEXT,
    score REAL,
    decision TEXT,            -- APPROVE | DECLINE | HOLD | STEP_UP
    decided_by TEXT,          -- model | rule | investigator | sentinel
    reason TEXT,
    features TEXT,            -- JSON
    label INTEGER,            -- ground truth from the simulator: evaluation only
    scenario TEXT,            -- ground truth from the simulator: evaluation only
    processed_at REAL
);
CREATE INDEX IF NOT EXISTS ix_txn_card_ts ON transactions(card_id, ts);
CREATE INDEX IF NOT EXISTS ix_txn_term_ts ON transactions(terminal_id, ts);
CREATE INDEX IF NOT EXISTS ix_txn_merch_ts ON transactions(merchant_id, ts);
CREATE INDEX IF NOT EXISTS ix_txn_ts ON transactions(ts);

CREATE TABLE IF NOT EXISTS card_status (
    card_id TEXT PRIMARY KEY,
    status TEXT NOT NULL,     -- blocked | watch
    reason TEXT,
    by_agent TEXT,
    case_id TEXT,
    ts REAL
);

CREATE TABLE IF NOT EXISTS merchant_watchlist (
    merchant_id TEXT PRIMARY KEY,
    merchant_name TEXT,
    reason TEXT,
    case_id TEXT,
    ts REAL
);

CREATE TABLE IF NOT EXISTS cases (
    case_id TEXT PRIMARY KEY,
    ts REAL,
    kind TEXT,                -- investigation | sentinel
    subject TEXT,             -- txn_id or sweep id
    agent_mode TEXT,          -- llm | rules
    verdict TEXT,
    risk INTEGER,
    pattern TEXT,
    summary TEXT,
    steps TEXT,               -- JSON audit trail of tool calls
    latency_ms INTEGER
);

CREATE TABLE IF NOT EXISTS actions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL,
    case_id TEXT,
    action TEXT,              -- block_card | watchlist_merchant | notify_cardholder | pending_approval
    target TEXT,
    reason TEXT,
    status TEXT               -- done | pending_human_approval
);
"""


class Store:
    def __init__(self, path: str):
        self.path = path
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._shared: sqlite3.Connection | None = None
        if path == ":memory:":  # one shared connection, otherwise each thread sees its own DB
            self._shared = sqlite3.connect(path, check_same_thread=False)
            self._shared.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    @property
    def conn(self) -> sqlite3.Connection:
        if self._shared is not None:
            return self._shared
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=30)
            c.row_factory = sqlite3.Row
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA synchronous=NORMAL")
            self._local.conn = c
        return c

    def q(self, sql: str, params: tuple | list = ()) -> list[dict[str, Any]]:
        return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def x(self, sql: str, params: tuple | list = ()) -> None:
        self.conn.execute(sql, params)
        self.conn.commit()

    # ------------------------------------------------------------------ transactions
    def insert_txn(self, txn: dict, score: float | None, decision: str, decided_by: str,
                   reason: str, features: dict | None) -> None:
        self.x(
            """INSERT OR REPLACE INTO transactions
               (txn_id, ts, card_id, terminal_id, merchant_id, merchant_name, mcc, amount, city, lat, lon,
                entry_mode, score, decision, decided_by, reason, features, label, scenario, processed_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (txn["txn_id"], txn["ts"], txn["card_id"], txn["terminal_id"], txn["merchant_id"],
             txn.get("merchant_name"), txn["mcc"], txn["amount"], txn.get("city"), txn["lat"], txn["lon"],
             txn.get("entry_mode"), score, decision, decided_by, reason,
             json.dumps(features) if features else None, txn.get("_label"), txn.get("_scenario"), time.time()),
        )

    def update_decision(self, txn_id: str, decision: str, decided_by: str, reason: str) -> None:
        self.x("UPDATE transactions SET decision=?, decided_by=?, reason=? WHERE txn_id=?",
               (decision, decided_by, reason, txn_id))

    def get_txn(self, txn_id: str) -> dict | None:
        rows = self.q("SELECT * FROM transactions WHERE txn_id=?", (txn_id,))
        return rows[0] if rows else None

    def card_history(self, card_id: str, before_ts: float, window_s: float, limit: int = 50) -> list[dict]:
        return self.q(
            """SELECT ts, amount, mcc, lat, lon, terminal_id, merchant_id, entry_mode, decision
               FROM transactions WHERE card_id=? AND ts<? AND ts>=? ORDER BY ts DESC LIMIT ?""",
            (card_id, before_ts, before_ts - window_s, limit),
        )

    def latest_ts(self) -> float | None:
        r = self.q("SELECT MAX(ts) AS m FROM transactions")
        return r[0]["m"] if r else None

    # ------------------------------------------------------------------ status
    def is_card_blocked(self, card_id: str) -> dict | None:
        rows = self.q("SELECT * FROM card_status WHERE card_id=? AND status='blocked'", (card_id,))
        return rows[0] if rows else None

    def block_card(self, card_id: str, reason: str, by_agent: str, case_id: str) -> bool:
        if self.is_card_blocked(card_id):
            return False
        self.x("INSERT OR REPLACE INTO card_status VALUES (?,?,?,?,?,?)",
               (card_id, "blocked", reason, by_agent, case_id, time.time()))
        return True

    def card_on_watch(self, card_id: str) -> dict | None:
        rows = self.q("SELECT * FROM card_status WHERE card_id=? AND status='watch'", (card_id,))
        return rows[0] if rows else None

    def watch_card(self, card_id: str, reason: str, by_agent: str, case_id: str) -> bool:
        if self.q("SELECT 1 FROM card_status WHERE card_id=?", (card_id,)):
            return False  # already blocked or watched
        self.x("INSERT INTO card_status VALUES (?,?,?,?,?,?)", (card_id, "watch", reason, by_agent, case_id, time.time()))
        return True

    def handled_cards(self, card_ids: list[str], include_watch: bool) -> set[str]:
        """Cards already decided: blocked, waiting for an analyst, or rejected by one
        (plus watched cards when include_watch)."""
        if not card_ids:
            return set()
        marks = ",".join("?" * len(card_ids))
        statuses = ("blocked", "watch") if include_watch else ("blocked",)
        rows = self.q(
            f"""SELECT card_id FROM card_status WHERE card_id IN ({marks}) AND status IN ({",".join("?" * len(statuses))})
                UNION
                SELECT target FROM actions WHERE action='block_card' AND target IN ({marks})
                  AND status IN ('pending_human_approval', 'rejected_by_analyst')""",
            [*card_ids, *statuses, *card_ids])
        return {r["card_id"] for r in rows}

    def auto_blocks_since(self, agent: str, since: float) -> int:
        return self.q("SELECT COUNT(*) AS n FROM card_status WHERE by_agent=? AND status='blocked' AND ts>=?",
                      (agent, since))[0]["n"]

    def is_merchant_watchlisted(self, merchant_id: str) -> bool:
        return bool(self.q("SELECT 1 FROM merchant_watchlist WHERE merchant_id=?", (merchant_id,)))

    def watchlist_merchant(self, merchant_id: str, name: str, reason: str, case_id: str) -> bool:
        if self.is_merchant_watchlisted(merchant_id):
            return False
        self.x("INSERT INTO merchant_watchlist VALUES (?,?,?,?,?)", (merchant_id, name, reason, case_id, time.time()))
        return True

    # ------------------------------------------------------------------ cases & actions
    def save_case(self, case: dict) -> None:
        self.x(
            """INSERT OR REPLACE INTO cases (case_id, ts, kind, subject, agent_mode, verdict, risk, pattern,
               summary, steps, latency_ms) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (case["case_id"], time.time(), case["kind"], case["subject"], case["agent_mode"], case["verdict"],
             case.get("risk"), case.get("pattern"), case.get("summary"), json.dumps(case.get("steps", [])),
             case.get("latency_ms")),
        )

    def log_action(self, case_id: str, action: str, target: str, reason: str, status: str = "done") -> None:
        self.x("INSERT INTO actions (ts, case_id, action, target, reason, status) VALUES (?,?,?,?,?,?)",
               (time.time(), case_id, action, target, reason, status))
