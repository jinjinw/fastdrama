from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any


_WRITE_LOCK = threading.Lock()


def _write(payload: dict[str, Any]) -> None:
    with _WRITE_LOCK:
        sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
        sys.stdout.flush()


def _run(payload: dict[str, Any]) -> None:
    request_id = str(payload.get("id") or "")
    try:
        command = [str(item) for item in payload.get("command") or []]
        command_env = dict(os.environ)
        command_env.update(
            {str(key): str(value) for key, value in (payload.get("env") or {}).items()}
        )
        timeout = payload.get("timeout")
        completed = subprocess.run(
            command,
            cwd=str(payload.get("cwd") or os.getcwd()),
            env=command_env,
            capture_output=True,
            text=True,
            timeout=float(timeout) if timeout is not None else None,
            check=False,
        )
        response = {
            "id": request_id,
            "returncode": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }
    except Exception as exc:
        response = {
            "id": request_id,
            "returncode": 1,
            "stdout": "",
            "stderr": f"{type(exc).__name__}: {exc}",
        }
    _write(response)


def main() -> int:
    workers = max(1, int(os.environ.get("SHORTDRAMA_CPU_POOL_WORKERS", "8")))
    _write({"type": "ready", "workers": workers})
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for line in sys.stdin:
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if payload.get("type") == "shutdown":
                break
            executor.submit(_run, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
