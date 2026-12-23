"""Process supervisor for running FastAPI and worker.py in one container.

Launches Uvicorn (0.0.0.0:$PORT) and worker.py directly without running
database migrations, forwards SIGTERM/SIGINT cleanly to both children, and
terminates the surviving child if either exits unexpectedly so no orphan
process remains.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from types import FrameType

POLL_S = 0.5
STOP_TIMEOUT_S = 10.0


def api_command(host: str, port: str) -> list[str]:
    return [
        sys.executable,
        "-m",
        "uvicorn",
        "app:serve",
        "--factory",
        "--host",
        host,
        "--port",
        port,
    ]


def worker_command() -> list[str]:
    return [sys.executable, "worker.py"]


def stop_children(
    procs: list[subprocess.Popen[bytes]], timeout_s: float = STOP_TIMEOUT_S
) -> None:
    """Terminate running children gracefully, then kill any still alive."""
    for proc in procs:
        if proc.poll() is None:
            proc.terminate()
    deadline = time.monotonic() + timeout_s
    for proc in procs:
        remaining = max(0.0, deadline - time.monotonic())
        if proc.poll() is None:
            try:
                proc.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5.0)


def supervise(
    commands: list[tuple[str, list[str]]],
    *,
    poll_s: float = POLL_S,
    stop_timeout_s: float = STOP_TIMEOUT_S,
) -> int:
    """Run commands together; stop all if any exits or a stop signal arrives."""
    stopping = False

    def _on_signal(signum: int, _frame: FrameType | None) -> None:
        nonlocal stopping
        stopping = True
        print(f"start: received signal {signum}, shutting down", flush=True)

    prev_term = signal.signal(signal.SIGTERM, _on_signal)
    prev_int = signal.signal(signal.SIGINT, _on_signal)
    procs: list[subprocess.Popen[bytes]] = []
    exit_code = 0
    try:
        for name, cmd in commands:
            print(f"start: launching {name}", flush=True)
            procs.append(subprocess.Popen(cmd))  # noqa: S603 - fixed internal commands
        while not stopping:
            for (name, _), proc in zip(commands, procs, strict=True):
                code = proc.poll()
                if code is not None:
                    print(f"start: {name} exited with code {code}", flush=True)
                    exit_code = code if code != 0 else 1
                    stopping = True
                    break
            if not stopping:
                time.sleep(poll_s)
    finally:
        stop_children(procs, timeout_s=stop_timeout_s)
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)
    return exit_code


def main() -> int:
    host = os.environ.get("HOST", "0.0.0.0")  # noqa: S104 - container bind for Render
    port = os.environ.get("PORT", "8000")
    return supervise(
        [
            ("api", api_command(host, port)),
            ("worker", worker_command()),
        ]
    )


if __name__ == "__main__":
    sys.exit(main())
