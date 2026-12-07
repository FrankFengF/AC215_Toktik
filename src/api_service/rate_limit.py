"""
rate_limit.py - per-client cap on POST /v1/generate (M3.8)

Purpose: The API is public (the browser calls it directly, and MS3 wants it reachable), and
         every /v1/generate keeps the model server busy for about a minute. This caps how
         many generate calls one client IP can make per minute, so one script or person
         cannot keep the model server (and its bill) running. Cheap endpoints are not limited.
Inputs:  config serving.generate_per_ip_per_min (0 = no limit); the request's client IP
Outputs: RateLimiter.check() -> None (allowed) or the seconds to wait (caller answers 429)
Run:     not a script; used by api_service/main.py

Limits are kept in memory per instance: with up to serving.api_service.max_instances
instances a client could get a few times the limit. Good enough as a cost guard; a shared
limit would need a store such as Redis, which is not worth it here.
"""

import math
import os
import threading
import time
from collections import deque

WINDOW_S = 60.0           # the limit is "N calls in any 60-second window"
MAX_TRACKED_CLIENTS = 10_000  # forget idle clients past this, so memory stays bounded


class RateLimiter:
    """Sliding-window counter: at most `limit` calls per client in any WINDOW_S seconds."""

    def __init__(self, limit: int, window_s: float = WINDOW_S):
        self.limit = limit
        self.window_s = window_s
        self._calls: dict[str, deque] = {}   # client -> timestamps of its recent calls
        self._lock = threading.Lock()        # FastAPI runs sync endpoints in a thread pool

    def check(self, client: str) -> int | None:
        """Record a call; None if allowed, else whole seconds until the next one is allowed."""
        if self.limit <= 0:
            return None  # limiting switched off
        now = time.monotonic()
        with self._lock:
            calls = self._calls.setdefault(client, deque())
            # ---- 1. drop the calls that have left the window ----
            while calls and calls[0] <= now - self.window_s:
                calls.popleft()
            # ---- 2. over the limit: say when the oldest call in the window expires ----
            if len(calls) >= self.limit:
                return max(1, math.ceil(calls[0] + self.window_s - now))
            calls.append(now)
            # ---- 3. keep memory bounded (rare: only with very many distinct clients) ----
            if len(self._calls) > MAX_TRACKED_CLIENTS:
                self._forget_idle(now)
            return None

    def _forget_idle(self, now: float):
        for key in [k for k, c in self._calls.items() if not c or c[-1] <= now - self.window_s]:
            del self._calls[key]


def client_ip(headers, peer: str | None, entries_after_client: int | None = None) -> str:
    """The caller's IP. Proxies we run APPEND to whatever X-Forwarded-For the caller sent, so
    the entries a caller cannot fake are at the end:
      - Cloud Run (run.app URL) appends the address it saw: "forged, client". Observed
        behaviour, not documented in Cloud Run's container contract.
      - GKE Ingress (Google's external Application Load Balancer) appends the client and then
        its own address: "forged, client, load balancer".
    `entries_after_client` says how many entries our proxies add after the client: 0 on Cloud
    Run, 1 behind the GKE Ingress. It defaults to env PROXY_ENTRIES_AFTER_CLIENT (0 if unset),
    which the Kubernetes overlay sets. Locally there is no such header and the socket peer is
    the client. Clients behind one NAT share a limit."""
    if entries_after_client is None:
        entries_after_client = int(os.getenv("PROXY_ENTRIES_AFTER_CLIENT", "0") or 0)
    forwarded = [e.strip() for e in headers.get("x-forwarded-for", "").split(",") if e.strip()]
    if forwarded:
        # ---- the client is the entry just before the ones our proxies appended ----
        index = len(forwarded) - 1 - entries_after_client
        return forwarded[max(index, 0)]  # fewer entries than expected: the oldest one
    return peer or "unknown"
