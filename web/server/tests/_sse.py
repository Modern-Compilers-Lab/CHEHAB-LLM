"""Minimal Server-Sent-Events reader for testing the replay endpoints.

Reads up to ``max_events`` SSE frames (or until ``max_seconds`` elapses) from a
streaming httpx response and returns them as ``[{"event", "data", "id"}]`` with
``data`` JSON-decoded when possible.
"""
from __future__ import annotations

import json
import time

import httpx


def read_sse(client: httpx.Client, url: str, *, max_events: int = 5,
             max_seconds: float = 20.0) -> list[dict]:
    events: list[dict] = []
    deadline = time.time() + max_seconds
    with client.stream("GET", url, timeout=max_seconds) as resp:
        resp.raise_for_status()
        cur: dict = {}
        for line in resp.iter_lines():
            if time.time() > deadline:
                break
            if line == "":  # frame boundary
                if cur:
                    raw = cur.get("data")
                    if isinstance(raw, str):
                        try:
                            cur["data"] = json.loads(raw)
                        except json.JSONDecodeError:
                            pass
                    events.append(cur)
                    cur = {}
                    if len(events) >= max_events:
                        break
                continue
            if line.startswith(":"):  # comment / keepalive
                continue
            field, _, value = line.partition(":")
            value = value[1:] if value.startswith(" ") else value
            if field in ("event", "id"):
                cur[field] = value
            elif field == "data":
                cur["data"] = (cur.get("data", "") + value) if "data" in cur else value
    return events
