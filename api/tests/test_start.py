"""Tests for the combined API + worker supervisor (start.py)."""

from __future__ import annotations

import signal
import sys
import threading
import time

import start


def test_commands_bind_expected_host_port_and_worker() -> None:
    assert start.api_command("0.0.0.0", "10000") == [
        sys.executable,
        "-m",
        "uvicorn",
        "app:serve",
        "--factory",
        "--host",
        "0.0.0.0",
        "--port",
        "10000",
    ]
    assert start.worker_command() == [sys.executable, "worker.py"]


def test_supervise_stops_sibling_when_one_process_exits() -> None:
    sleeper = [sys.executable, "-c", "import time; time.sleep(30)"]
    crasher = [sys.executable, "-c", "import sys, time; time.sleep(0.15); sys.exit(7)"]
    started = time.monotonic()
    code = start.supervise([("sleeper", sleeper), ("crasher", crasher)], poll_s=0.05)
    elapsed = time.monotonic() - started
    assert code == 7
    assert elapsed < 5.0


def test_supervise_exits_cleanly_on_sigterm() -> None:
    sleeper = [sys.executable, "-c", "import time; time.sleep(30)"]

    def trigger() -> None:
        time.sleep(0.25)
        signal.raise_signal(signal.SIGTERM)

    t = threading.Thread(target=trigger, daemon=True)
    t.start()
    started = time.monotonic()
    code = start.supervise([("s1", sleeper), ("s2", sleeper)], poll_s=0.05)
    t.join(timeout=2.0)
    elapsed = time.monotonic() - started
    assert code == 0
    assert elapsed < 5.0
