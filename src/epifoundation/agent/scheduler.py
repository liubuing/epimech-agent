"""Lightweight periodic data synchronization for the local agent."""

from __future__ import annotations

import argparse
import signal
import threading
import time
from pathlib import Path

from .core import EpiMechAgent


class SyncScheduler:
    def __init__(self, agent: EpiMechAgent, sources: list[dict], interval_seconds: float):
        if interval_seconds <= 0:
            raise ValueError("interval_seconds must be positive")
        self.agent = agent
        self.sources = sources
        self.interval_seconds = float(interval_seconds)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def run_once(self) -> list[dict]:
        results = []
        for source in self.sources:
            name = source.get("source", "local")
            kwargs = {key: value for key, value in source.items() if key != "source"}
            try:
                result = self.agent.sync_data(name, **kwargs)
            except Exception as exc:
                result = {"status": "error", "source": name, "error": str(exc)}
            results.append(result)
        return results

    def _loop(self) -> None:
        while not self._stop.is_set():
            started = time.monotonic()
            self.run_once()
            elapsed = time.monotonic() - started
            self._stop.wait(max(1.0, self.interval_seconds - elapsed))

    def start(self, run_immediately: bool = True) -> None:
        if self._thread and self._thread.is_alive():
            raise RuntimeError("Scheduler is already running")
        self._stop.clear()
        if run_immediately:
            self.run_once()
        self._thread = threading.Thread(target=self._loop, name="epimech-sync", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)


def main() -> None:
    parser = argparse.ArgumentParser(description="Synchronize EpiMech agent data sources")
    parser.add_argument("--config", default="configs/agent.yaml")
    parser.add_argument("--source", default="local")
    parser.add_argument("--data-path", default="artifacts/demo_data.npz")
    parser.add_argument("--interval-hours", type=float, default=24.0)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    agent = EpiMechAgent(args.config, device=args.device)
    scheduler = SyncScheduler(agent, [{"source": args.source, "data_path": args.data_path}], args.interval_hours * 3600.0)
    if args.once:
        print(scheduler.run_once())
        agent.close()
        return

    def handle_signal(signum, frame):
        scheduler.stop()

    signal.signal(signal.SIGINT, handle_signal)
    signal.signal(signal.SIGTERM, handle_signal)
    scheduler.start(run_immediately=True)
    try:
        while scheduler._thread and scheduler._thread.is_alive():
            time.sleep(1)
    finally:
        scheduler.stop()
        agent.close()


if __name__ == "__main__":
    main()
