"""Message bus abstraction.

`KafkaBus` is the real thing (used by `make` targets and the Docker stack).
`InMemoryBus` has the same interface so unit tests and the `--local` demo run without Docker.

Delivery is at-least-once on both: `consume_batches` yields one polled batch at a time and
commits its offsets only when the caller asks for the next batch, i.e. after it has finished
processing this one. A crash mid-batch replays the batch instead of losing it.
"""

from __future__ import annotations

import json
import logging
import threading
import time
from collections import defaultdict
from typing import Iterator, Protocol

from fraud.config import ALL_TOPICS

log = logging.getLogger(__name__)


class Bus(Protocol):
    def publish(self, topic: str, value: dict, key: str | None = None) -> None: ...
    def consume_batches(self, topics: list[str], group_id: str, stop: threading.Event,
                        max_records: int = 500) -> Iterator[list[tuple[str, dict]]]: ...
    def flush(self) -> None: ...


def consume(bus: Bus, topics: list[str], group_id: str, stop: threading.Event) -> Iterator[tuple[str, dict]]:
    """One record at a time; a batch is committed once its last record has been processed."""
    for batch in bus.consume_batches(topics, group_id, stop):
        yield from batch


class KafkaBus:
    """JSON-over-Kafka. Transactions are keyed by card_id so one card's events stay ordered
    within a partition -- velocity and geo features depend on that ordering."""

    def __init__(self, bootstrap: str, partitions: int = 3):
        from kafka import KafkaProducer

        self.bootstrap = bootstrap
        self._ensure_topics(partitions)
        self._producer = KafkaProducer(
            bootstrap_servers=bootstrap,
            value_serializer=lambda v: json.dumps(v, default=str).encode(),
            key_serializer=lambda k: k.encode() if k else None,
            acks="all",
            linger_ms=5,
        )

    def _ensure_topics(self, partitions: int) -> None:
        from kafka.admin import KafkaAdminClient, NewTopic
        from kafka.errors import TopicAlreadyExistsError

        admin = KafkaAdminClient(bootstrap_servers=self.bootstrap, client_id="fraud-admin")
        try:
            existing = set(admin.list_topics())
            missing = [NewTopic(t, num_partitions=partitions, replication_factor=1)
                       for t in ALL_TOPICS if t not in existing]
            if missing:
                admin.create_topics(missing)
                log.info("created topics: %s", [t.name for t in missing])
        except TopicAlreadyExistsError:
            pass
        finally:
            admin.close()

    def publish(self, topic: str, value: dict, key: str | None = None) -> None:
        self._producer.send(topic, key=key, value=value)

    def flush(self) -> None:
        self._producer.flush()

    def consume_batches(self, topics: list[str], group_id: str, stop: threading.Event,
                        max_records: int = 500) -> Iterator[list[tuple[str, dict]]]:
        from kafka import KafkaConsumer

        consumer = KafkaConsumer(
            *topics,
            bootstrap_servers=self.bootstrap,
            group_id=group_id,
            value_deserializer=lambda b: json.loads(b.decode()),
            auto_offset_reset="earliest",
            enable_auto_commit=False,      # commit only after the batch is processed
            max_poll_records=max_records,  # keep a batch well inside max_poll_interval_ms
        )
        try:
            while not stop.is_set():
                polled = consumer.poll(timeout_ms=500)
                batch = [(rec.topic, rec.value) for records in polled.values() for rec in records]
                if batch:
                    yield batch
                    consumer.commit()      # the caller came back for more: this batch is done
        finally:
            consumer.close(autocommit=False)


class InMemoryBus:
    """Append-only log per topic with an offset per (group, topic) -- a tiny Kafka stand-in."""

    def __init__(self) -> None:
        self._logs: dict[str, list[dict]] = defaultdict(list)
        self._offsets: dict[tuple[str, str], int] = defaultdict(int)
        self._cond = threading.Condition()

    def publish(self, topic: str, value: dict, key: str | None = None) -> None:
        with self._cond:
            self._logs[topic].append(value)
            self._cond.notify_all()

    def flush(self) -> None:
        pass

    def consume_batches(self, topics: list[str], group_id: str, stop: threading.Event,
                        max_records: int = 500) -> Iterator[list[tuple[str, dict]]]:
        while not stop.is_set():
            batch: list[tuple[str, dict]] = []
            ends: dict[str, int] = {}
            with self._cond:
                for t in topics:
                    off = self._offsets[(group_id, t)]
                    new = self._logs[t][off:off + max_records - len(batch)]
                    if new:
                        ends[t] = off + len(new)
                        batch.extend((t, v) for v in new)
                if not batch:
                    self._cond.wait(timeout=0.5)
                    continue
            yield batch
            with self._cond:  # commit
                for t, end in ends.items():
                    self._offsets[(group_id, t)] = end

    def size(self, topic: str) -> int:
        with self._cond:
            return len(self._logs[topic])


def make_bus(kind: str, bootstrap: str) -> Bus:
    if kind == "kafka":
        for attempt in range(10):
            try:
                return KafkaBus(bootstrap)
            except Exception as exc:  # broker still starting
                log.warning("Kafka not ready (%s), retry %d/10", exc, attempt + 1)
                time.sleep(3)
        raise RuntimeError(f"Could not connect to Kafka at {bootstrap}")
    return InMemoryBus()
