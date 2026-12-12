"""Deterministic reference data: cardholders, merchants and POS terminals.

In a real issuer this is core-banking / acquirer master data. Here it is generated from a fixed
seed so the simulator, the stream scorer and the agents all see the same universe without
having to share files.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from functools import lru_cache

CITIES = {
    "New York": (40.7128, -74.0060),
    "Boston": (42.3601, -71.0589),
    "Chicago": (41.8781, -87.6298),
    "Miami": (25.7617, -80.1918),
    "Atlanta": (33.7490, -84.3880),
    "Dallas": (32.7767, -96.7970),
    "Denver": (39.7392, -104.9903),
    "Seattle": (47.6062, -122.3321),
    "San Francisco": (37.7749, -122.4194),
    "Los Angeles": (34.0522, -118.2437),
}

# MCC -> (description, inherent risk 0..1, typical ticket in USD)
MCC = {
    "5411": ("Grocery", 0.05, 60),
    "5812": ("Restaurant", 0.05, 45),
    "5541": ("Fuel", 0.10, 50),
    "5912": ("Pharmacy", 0.05, 30),
    "4121": ("Taxi", 0.05, 25),
    "5999": ("Misc retail", 0.20, 70),
    "5732": ("Electronics", 0.55, 400),
    "5944": ("Jewelry", 0.65, 900),
    "6051": ("Gift cards / quasi-cash", 0.85, 300),
}
HIGH_RISK_MCC = {"5732", "5944", "6051"}
EVERYDAY_MCC = ["5411", "5812", "5541", "5912", "4121", "5999"]


@dataclass(frozen=True)
class Card:
    card_id: str
    home_city: str
    home_lat: float
    home_lon: float
    spend_factor: float    # personal multiplier on typical ticket sizes
    phone_verified: bool   # can we step-up via push/SMS?


@dataclass(frozen=True)
class Terminal:
    terminal_id: str
    merchant_id: str
    merchant_name: str
    mcc: str
    city: str
    lat: float
    lon: float


@dataclass(frozen=True)
class ReferenceData:
    cards: dict[str, Card]
    terminals: dict[str, Terminal]

    def terminals_in(self, city: str, mccs: set[str] | list[str] | None = None) -> list[Terminal]:
        return [t for t in self.terminals.values()
                if t.city == city and (mccs is None or t.mcc in mccs)]


MERCHANT_WORDS = {
    "5411": ["FreshMart", "GreenGrocer", "DailyBasket"],
    "5812": ["Bistro 21", "Taco Loco", "Noodle Bar"],
    "5541": ["FuelUp", "QuickGas"],
    "5912": ["CarePharm", "HealthPlus"],
    "4121": ["CityCab", "MetroRide"],
    "5999": ["Corner Kiosk", "Variety Hub", "Vend&Go"],
    "5732": ["TechWorld", "Gadget Depot"],
    "5944": ["Golden Carat", "Lux Gems"],
    "6051": ["GiftCard Express", "PrepaidPoint"],
}


@lru_cache(maxsize=1)
def load_reference(seed: int = 42, n_cards: int = 800) -> ReferenceData:
    rng = random.Random(seed)
    cities = list(CITIES)

    terminals: dict[str, Terminal] = {}
    m_idx = 0
    for city in cities:
        lat0, lon0 = CITIES[city]
        for mcc, names in MERCHANT_WORDS.items():
            for name in names:
                m_idx += 1
                merchant_id = f"M{m_idx:04d}"
                for k in range(1 + (mcc in EVERYDAY_MCC)):
                    tid = f"T{len(terminals) + 1:05d}"
                    terminals[tid] = Terminal(
                        terminal_id=tid, merchant_id=merchant_id,
                        merchant_name=f"{name} {city}", mcc=mcc, city=city,
                        lat=lat0 + rng.uniform(-0.08, 0.08), lon=lon0 + rng.uniform(-0.08, 0.08),
                    )

    cards: dict[str, Card] = {}
    for i in range(n_cards):
        city = rng.choice(cities)
        lat0, lon0 = CITIES[city]
        cid = f"C{i + 1:06d}"
        cards[cid] = Card(
            card_id=cid,
            home_city=city,
            home_lat=lat0 + rng.uniform(-0.1, 0.1),
            home_lon=lon0 + rng.uniform(-0.1, 0.1),
            spend_factor=round(rng.lognormvariate(math.log(1.0), 0.35), 3),
            phone_verified=rng.random() < 0.9,
        )
    return ReferenceData(cards=cards, terminals=terminals)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))
