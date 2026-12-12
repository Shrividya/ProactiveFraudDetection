"""POS device simulator.

Emits authorisation requests the way a fleet of POS terminals would, mixed with three fraud
patterns. Every event carries ground truth in `_label` / `_scenario`; the scorer stores it for
evaluation only -- it is never used as a feature and the agents' tools never return it.

Fraud patterns
--------------
* card testing (single card): a burst of tiny probes, then a large cash-out purchase.
* card-testing ring: a crew probes MANY stolen cards at one weak terminal over a few minutes,
  then cashes each card out 15-60 min later elsewhere. Each probe alone looks harmless -- this
  is what the Sentinel agent catches proactively across the stream.
* impossible travel: a cloned card is swiped far from the cardholder's last real transaction,
  sooner than anyone could fly there, followed by follow-on purchases. Genuine cardholders obey
  `travel_time_s`, so only fraud (or a genuine purchase next to a clone's) breaks physics.
* unusual high-value: out-of-pattern purchase (4-10x the cardholder's norm) at a high-risk merchant. Most of it
  flows through a couple of colluding "fence" merchants -- the Sentinel watchlists them.

Run live:  python -m fraud.simulator --bus kafka
"""

from __future__ import annotations

import argparse
import heapq
import itertools
import logging
import math
import random
import threading
import time
import uuid

from fraud.config import TOPIC_TRANSACTIONS, get_settings
from fraud.reference import CITIES, EVERYDAY_MCC, MCC, ReferenceData, Terminal, haversine_km, load_reference

log = logging.getLogger("simulator")

ATTACK_WEIGHTS = {"card_testing": 0.25, "ring": 0.15, "impossible_travel": 0.30, "high_value": 0.30}

# Genuine cardholders obey physics: across town at street speed, between cities by plane
# (gate-to-gate speed plus airport time). Both stay well under the 900 km/h "impossible" line.
LOCAL_KMH = 40.0
FLIGHT_KMH = 700.0
AIRPORT_S = 3600.0
TRIP_PROB = 0.01                       # chance a purchase starts a trip to another city
TRIP_S = (6 * 3600, 48 * 3600)         # how long a trip lasts


def travel_time_s(km: float) -> float:
    """Minimum time a genuine cardholder needs to cover `km`."""
    if km < 150:
        return km / LOCAL_KMH * 3600
    return km / FLIGHT_KMH * 3600 + AIRPORT_S


class PosSimulator:
    def __init__(self, ref: ReferenceData | None = None, seed: int = 7, fraud_rate: float = 0.012,
                 mean_gap_s: float = 4.0, start_ts: float | None = None):
        self.ref = ref or load_reference()
        self.rng = random.Random(seed)
        self.fraud_rate = fraud_rate
        self.mean_gap_s = mean_gap_s
        self.clock = start_ts if start_ts is not None else time.time()
        self._heap: list[tuple[float, int, dict]] = []
        self._seq = itertools.count()
        self._cards = list(self.ref.cards.values())
        # where each genuine cardholder last paid: card -> (ts, lat, lon, city). Fraud does not
        # move the real cardholder, so attacks never update it.
        self._last_seen: dict[str, tuple[float, float, float, str]] = {}
        self._trip: dict[str, tuple[str, float]] = {}  # card -> (city, trip ends at)

        hv = [t for t in self.ref.terminals.values() if t.mcc in {"5732", "5944"}]
        self.fence_terminals = self.rng.sample(hv, 2)          # colluding merchants
        self._ring_terminal: Terminal | None = None
        self._ring_until = 0.0

    # ------------------------------------------------------------------ helpers
    def _txn(self, ts: float, card_id: str, t: Terminal, amount: float, entry: str,
             label: int, scenario: str) -> dict:
        return {
            "txn_id": uuid.UUID(int=self.rng.getrandbits(128)).hex[:16],
            "ts": round(ts, 3),
            "card_id": card_id,
            "terminal_id": t.terminal_id,
            "merchant_id": t.merchant_id,
            "merchant_name": t.merchant_name,
            "mcc": t.mcc,
            "amount": round(max(amount, 0.5), 2),
            "currency": "USD",
            "city": t.city,
            "lat": round(t.lat, 5),
            "lon": round(t.lon, 5),
            "entry_mode": entry,
            "_label": label,
            "_scenario": scenario,
        }

    def _schedule(self, txn: dict) -> None:
        heapq.heappush(self._heap, (txn["ts"], next(self._seq), txn))

    def _ticket(self, mcc: str, card_factor: float, scale: float = 1.0) -> float:
        base = MCC[mcc][2]
        return self.rng.lognormvariate(math.log(base * card_factor * scale), 0.45)

    def _far_city(self, home: str) -> str:
        hlat, hlon = CITIES[home]
        far = [c for c, (la, lo) in CITIES.items() if abs(la - hlat) + abs(lo - hlon) > 12]
        return self.rng.choice(far or [c for c in CITIES if c != home])

    # ------------------------------------------------------------------ legit traffic
    def _reachable(self, card_id: str, t: Terminal, ts: float) -> bool:
        last = self._last_seen.get(card_id)
        if last is None:
            return True
        return ts - last[0] >= travel_time_s(haversine_km(last[1], last[2], t.lat, t.lon))

    def _wanted_city(self, card, ts: float) -> str:
        trip = self._trip.get(card.card_id)
        if trip and ts < trip[1]:
            return trip[0]
        self._trip.pop(card.card_id, None)
        if self.rng.random() < TRIP_PROB:
            return self.rng.choice([c for c in CITIES if c != card.home_city])
        return card.home_city

    def _legit(self, ts: float) -> None:
        # pick a cardholder who can physically be at the chosen terminal by now
        for _ in range(20):
            card = self.rng.choice(self._cards)
            city = self._wanted_city(card, ts)
            last = self._last_seen.get(card.card_id)
            if last and last[3] != city and not self._reachable_city(last, city, ts):
                city = last[3]  # flight not possible yet: still where they last paid
            kind = self.rng.choices(["everyday", "small", "big"], [0.88, 0.10, 0.02])[0]
            if kind == "small":      # coffee, parking, vending: looks like a card-testing probe
                t = self.rng.choice(self.ref.terminals_in(city, {"5999", "5812", "4121"}))
            elif kind == "big":      # genuine splurge: looks like high-value fraud
                t = self.rng.choice(self.ref.terminals_in(city, {"5732", "5944", "6051"}))
            else:
                t = self.rng.choice(self.ref.terminals_in(city, EVERYDAY_MCC))
            if self._reachable(card.card_id, t, ts):
                break
        else:
            return  # everyone sampled is mid-journey; skip this tick
        if city != card.home_city and card.card_id not in self._trip:
            self._trip[card.card_id] = (city, ts + self.rng.uniform(*TRIP_S))
        if kind == "small":
            amount = self.rng.uniform(0.75, 5.0)
        elif kind == "big":
            amount = self._ticket(t.mcc, card.spend_factor, scale=self.rng.uniform(1.5, 7))
        else:
            amount = self._ticket(t.mcc, card.spend_factor)
        # chip failures fall back to swipe or a keyed PAN even for genuine cardholders
        entry = self.rng.choices(["chip", "contactless", "swipe", "manual_keyed"], [0.55, 0.38, 0.05, 0.02])[0]
        scenario = {"small": "legit_small", "big": "legit_big"}.get(kind, "legit")
        if city != card.home_city:
            scenario = "legit_travel"
        self._genuine(ts, card.card_id, t, amount, entry, scenario)

    def _reachable_city(self, last: tuple, city: str, ts: float) -> bool:
        lat, lon = CITIES[city]
        return ts - last[0] >= travel_time_s(haversine_km(last[1], last[2], lat, lon))

    def _genuine(self, ts: float, card_id: str, t: Terminal, amount: float, entry: str, scenario: str) -> None:
        self._last_seen[card_id] = (ts, t.lat, t.lon, t.city)
        self._schedule(self._txn(ts, card_id, t, amount, entry, 0, scenario))

    # ------------------------------------------------------------------ attacks
    def _attack(self, ts: float) -> None:
        kind = self.rng.choices(list(ATTACK_WEIGHTS), list(ATTACK_WEIGHTS.values()))[0]
        getattr(self, f"_attack_{kind}")(ts)

    def _cashout(self, ts: float, card_id: str, scenario: str) -> None:
        card = self.ref.cards[card_id]
        if self.rng.random() < 0.5:   # obvious: gift cards / electronics anywhere
            t = self.rng.choice(self.ref.terminals_in(self.rng.choice(list(CITIES)), {"6051", "5732"}))
            amount = self.rng.uniform(200, 1500)
        else:                         # quieter: mid-size goods close to the victim's home
            t = self.rng.choice(self.ref.terminals_in(card.home_city, {"5541", "5411", "5999", "5732"}))
            amount = self._ticket(t.mcc, card.spend_factor, scale=self.rng.uniform(1.5, 4))
        entry = self.rng.choices(["swipe", "manual_keyed", "contactless"], [0.45, 0.35, 0.20])[0]
        self._schedule(self._txn(ts, card_id, t, amount, entry, 1, scenario))

    def _attack_card_testing(self, ts: float) -> None:
        card = self.rng.choice(self._cards)
        city = card.home_city if self.rng.random() < 0.6 else self.rng.choice(list(CITIES))
        probes = self.rng.randint(3, 7)
        t = self.rng.choice(self.ref.terminals_in(city, {"5999", "5812"}))  # one terminal per session
        t_at = ts
        for _ in range(probes):
            entry = "manual_keyed" if self.rng.random() < 0.7 else "contactless"
            self._schedule(self._txn(t_at, card.card_id, t, self.rng.uniform(0.5, 4.0),
                                     entry, 1, "card_testing_probe"))
            t_at += self.rng.uniform(10, 45)
        self._cashout(t_at + self.rng.uniform(60, 600), card.card_id, "card_testing_cashout")

    def _attack_ring(self, ts: float) -> None:
        if self._ring_terminal is None or ts > self._ring_until:
            kiosks = [t for t in self.ref.terminals.values() if t.mcc == "5999"]
            self._ring_terminal = self.rng.choice(kiosks)
            self._ring_until = ts + 3 * 3600  # the crew moves on after a few hours
        t = self._ring_terminal
        t_at = ts
        local = [c for c in self._cards if c.home_city == t.city]
        n = self.rng.randint(4, 8)
        # crews mostly test locally sourced stolen numbers, mixed with a few out-of-town ones
        victims = self.rng.sample(local, min(n - 1, len(local))) + self.rng.sample(self._cards, 1)
        for card in victims:
            for _ in range(self.rng.randint(1, 2)):
                entry = "manual_keyed" if self.rng.random() < 0.35 else "contactless"
                self._schedule(self._txn(t_at, card.card_id, t, self.rng.uniform(0.5, 4.0),
                                         entry, 1, "ring_probe"))
                t_at += self.rng.uniform(15, 90)
            self._cashout(t_at + self.rng.uniform(15 * 60, 60 * 60), card.card_id, "ring_cashout")

    def _attack_impossible_travel(self, ts: float) -> None:
        card = self.rng.choice(self._cards)
        home = self.rng.choice(self.ref.terminals_in(card.home_city, EVERYDAY_MCC))
        if not self._reachable(card.card_id, home, ts):
            return  # the real cardholder is travelling; no clean anchor purchase
        self._genuine(ts, card.card_id, home, self._ticket(home.mcc, card.spend_factor), "chip", "legit")
        far = self._far_city(card.home_city)
        km = haversine_km(home.lat, home.lon, *CITIES[far])
        # the clone surfaces sooner than anyone could fly there (implied speed >= 1,200 km/h)
        latest = max(km / 1200.0 * 3600, 11 * 60)
        t_at = ts + self.rng.uniform(10 * 60, latest)
        for i in range(self.rng.randint(2, 4)):  # first hit + follow-on purchases
            t = self.rng.choice(self.ref.terminals_in(far, {"5732", "6051", "5541", "5411", "5812"}))
            amount = self._ticket(t.mcc, card.spend_factor, scale=self.rng.uniform(1.0, 2.5))
            entry = "swipe" if self.rng.random() < 0.6 else "contactless"
            self._schedule(self._txn(t_at, card.card_id, t, amount, entry, 1, "impossible_travel"))
            t_at += self.rng.uniform(4 * 60, 20 * 60)

    def _attack_high_value(self, ts: float) -> None:
        card = self.rng.choice(self._cards)
        t = (self.rng.choice(self.fence_terminals) if self.rng.random() < 0.7
             else self.rng.choice([x for x in self.ref.terminals.values() if x.mcc in {"5732", "5944"}]))
        t_at = ts
        for _ in range(self.rng.randint(1, 2)):
            amount = self._ticket(t.mcc, card.spend_factor, scale=self.rng.uniform(2.5, 10))
            self._schedule(self._txn(t_at, card.card_id, t, amount,
                                     self.rng.choice(["swipe", "manual_keyed", "contactless"]), 1, "high_value"))
            t_at += self.rng.uniform(10 * 60, 40 * 60)

    # ------------------------------------------------------------------ driver
    def step(self) -> list[dict]:
        """Advance the simulated clock by one inter-arrival gap; return events now due."""
        self.clock += self.rng.expovariate(1.0 / self.mean_gap_s)
        self._legit(self.clock)
        if self.rng.random() < self.fraud_rate:
            self._attack(self.clock)
        due = []
        while self._heap and self._heap[0][0] <= self.clock:
            due.append(heapq.heappop(self._heap)[2])
        return due

    def generate(self, hours: float) -> list[dict]:
        end = self.clock + hours * 3600
        out: list[dict] = []
        while self.clock < end:
            out.extend(self.step())
        return out


def resume_ts(db_path: str) -> float:
    """Where simulated time starts. The clock runs `speed`x faster than wall time, so a run ends in
    the future; restarting at time.time() would write timestamps before the previous run's and
    break card histories and the Sentinel's notion of "now". Continue after the latest event."""
    from fraud.store import Store

    return max(time.time(), (Store(db_path).latest_ts() or 0.0) + 1.0)


def run(bus, stop: threading.Event, speed: float, max_minutes: float | None = None, seed: int = 7) -> None:
    s = get_settings()
    sim = PosSimulator(seed=seed, fraud_rate=s.sim_fraud_rate, mean_gap_s=s.sim_mean_gap_s,
                       start_ts=resume_ts(s.db_path))
    log.info("POS simulator started: %.0fx speed, fence merchants=%s",
             speed, [t.merchant_name for t in sim.fence_terminals])
    started, sent = time.time(), 0
    while not stop.is_set():
        prev = sim.clock
        for txn in sim.step():
            bus.publish(TOPIC_TRANSACTIONS, txn, key=txn["card_id"])
            sent += 1
        time.sleep(max(0.0, (sim.clock - prev) / speed))
        if sent and sent % 500 == 0:
            bus.flush()
            log.info("sent %d transactions", sent)
        if max_minutes and time.time() - started > max_minutes * 60:
            break
    bus.flush()


def main() -> None:
    from fraud.bus import make_bus

    p = argparse.ArgumentParser(description="Stream simulated POS transactions")
    p.add_argument("--bus", default="kafka", choices=["kafka", "memory"])
    p.add_argument("--speed", type=float, default=get_settings().sim_speed)
    p.add_argument("--minutes", type=float, default=None, help="stop after N real minutes")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    bus = make_bus(args.bus, get_settings().kafka_bootstrap)
    try:
        run(bus, threading.Event(), args.speed, args.minutes)
    except KeyboardInterrupt:
        bus.flush()


if __name__ == "__main__":
    main()
