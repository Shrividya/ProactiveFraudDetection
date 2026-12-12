"""One-command demo: simulator, stream scorer, Investigator and Sentinel agents together.

    python -m fraud.demo --bus kafka --minutes 5     # through Kafka (docker compose up first)
    python -m fraud.demo --bus memory --minutes 2    # no Docker: in-memory bus

Each component is the same `run()` used by its standalone process; here they share one process
as threads for convenience. Trains and registers a model first if there is no champion yet.
"""

from __future__ import annotations

import argparse
import logging
import os
import threading
import time

from fraud.config import get_settings


def main() -> None:
    p = argparse.ArgumentParser(description="Run the full proactive fraud pipeline")
    p.add_argument("--bus", default="kafka", choices=["kafka", "memory"])
    p.add_argument("--minutes", type=float, default=5.0, help="real minutes to run")
    p.add_argument("--speed", type=float, default=None, help="simulated seconds per real second")
    p.add_argument("--fresh", action="store_true", help="delete the operational DB first")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)-12s %(message)s", datefmt="%H:%M:%S")
    for noisy in ("mlflow", "httpx", "httpx2", "anthropic", "urllib3", "alembic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.getLogger("kafka").setLevel(logging.ERROR)  # transient coordinator warnings at startup
    log = logging.getLogger("demo")
    s = get_settings()

    if args.fresh:
        for suffix in ("", "-wal", "-shm"):
            if os.path.exists(s.db_path + suffix):
                os.remove(s.db_path + suffix)
        log.info("removed %s", s.db_path)

    from fraud.model import champion_version, train

    if champion_version() is None:
        log.info("no champion model in MLflow (%s) -> training one first", s.mlflow_uri)
        train(seed=1, include_production=False)

    from fraud import scorer, simulator
    from fraud.agents import investigator, sentinel
    from fraud.bus import make_bus
    from fraud.report import render
    from fraud.metrics import summary
    from fraud.store import Store

    bus = make_bus(args.bus, s.kafka_bootstrap)
    stop = threading.Event()
    threads = [
        threading.Thread(target=scorer.run, args=(bus, stop), name="scorer", daemon=True),
        threading.Thread(target=investigator.run, args=(bus, stop), name="investigator", daemon=True),
        threading.Thread(target=sentinel.run, args=(bus, stop), name="sentinel", daemon=True),
        threading.Thread(target=simulator.run, args=(bus, stop, args.speed or s.sim_speed),
                         name="simulator", daemon=True),
    ]
    for t in threads:
        t.start()
        time.sleep(1.0)  # let consumers subscribe before the simulator starts producing

    log.info("pipeline running on %s bus for %.1f minutes (Ctrl+C to stop early)", args.bus, args.minutes)
    try:
        stop.wait(args.minutes * 60)
    except KeyboardInterrupt:
        pass
    stop.set()
    time.sleep(3)  # let in-flight investigations finish
    bus.flush()
    from fraud.model import export_production_labels

    export_production_labels(s.db_path, s.labels_path)  # labelled traffic for the Airflow retrain
    print(render(summary(Store(s.db_path))))


if __name__ == "__main__":
    main()
