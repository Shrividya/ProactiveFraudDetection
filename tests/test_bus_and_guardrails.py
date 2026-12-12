import threading

from fraud.agents.tools import ActionExecutor
from fraud.bus import InMemoryBus, consume
from fraud.store import Store


def test_in_memory_bus_delivers_in_order_per_group():
    bus = InMemoryBus()
    for i in range(5):
        bus.publish("t", {"i": i})
    stop = threading.Event()
    got = []
    for _, v in consume(bus, ["t"], "g1", stop):
        got.append(v["i"])
        if len(got) == 5:
            stop.set()
    assert got == [0, 1, 2, 3, 4]
    # an independent consumer group sees the whole log too
    stop2 = threading.Event()
    first = next(iter(consume(bus, ["t"], "g2", stop2)))
    assert first[1]["i"] == 0


def test_batch_is_committed_only_after_processing():
    bus = InMemoryBus()
    for i in range(5):
        bus.publish("t", {"i": i})
    stop = threading.Event()
    gen = bus.consume_batches(["t"], "g", stop, max_records=3)
    assert [v["i"] for _, v in next(gen)] == [0, 1, 2]
    gen.close()  # crash before finishing the batch: nothing committed
    gen = bus.consume_batches(["t"], "g", stop, max_records=3)
    assert [v["i"] for _, v in next(gen)] == [0, 1, 2]  # replayed
    assert [v["i"] for _, v in next(gen)] == [3, 4]     # asking for more committed the first batch


def test_executor_only_acts_on_evidence_and_caps_bulk(monkeypatch):
    monkeypatch.setenv("FRAUD_MAX_AUTO_BLOCK", "3")
    store = Store(":memory:")
    ex = ActionExecutor(store)
    r = ex.block_cards(["C1", "C2", "EVIL"], allowed={"C1", "C2"}, reason="t", case_id="k", agent="test")
    assert r["blocked"] == ["C1", "C2"] and r["rejected"] == ["EVIL"]
    assert store.is_card_blocked("C1") and not store.is_card_blocked("EVIL")

    # the budget is per agent over a rolling window: 2 of 3 used, so 1 more now, the rest queued
    many = [f"D{i}" for i in range(5)]
    r = ex.block_cards(many, allowed=set(many), reason="t", case_id="k2", agent="test")
    assert r["blocked"] == ["D0"] and r["pending_approval"] == ["D1", "D2", "D3", "D4"]
    assert store.is_card_blocked("D0") and not store.is_card_blocked("D1")

    # splitting a bulk action across calls does not get around the budget
    r = ex.block_cards(["E1"], allowed={"E1"}, reason="t", case_id="k3", agent="test")
    assert r["blocked"] == [] and r["pending_approval"] == ["E1"]

    # cards already queued are not queued again by a later sweep
    r = ex.block_cards(many, allowed=set(many), reason="t", case_id="k4", agent="test")
    assert r["blocked"] == [] and r["pending_approval"] == []
    n = store.q("SELECT COUNT(*) AS n FROM actions WHERE status='pending_human_approval'")[0]["n"]
    assert n == 5


def test_analyst_approval_and_rejection():
    bus = InMemoryBus()
    store = Store(":memory:")
    ex = ActionExecutor(store, bus)
    store.log_action("k", "block_card", "C9", "ring", "pending_human_approval")
    store.log_action("k", "block_card", "C8", "ring", "pending_human_approval")
    ids = {r["target"]: r["id"] for r in store.q("SELECT id, target FROM actions")}

    assert ex.approve_pending([ids["C9"]]) == ["C9"]
    assert store.is_card_blocked("C9")["by_agent"] == "analyst"
    assert ex.reject_pending([ids["C8"]]) == ["C8"]
    assert not store.is_card_blocked("C8")
    # a rejected card counts as handled: the Sentinel will not propose it again
    assert store.handled_cards(["C8"], include_watch=True) == {"C8"}
    assert ex.approve_pending([ids["C8"]]) == []  # no longer pending
    assert bus.size("fraud.actions") == 2
