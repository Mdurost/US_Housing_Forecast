"""Request protection: per-client rate limiting and security response headers."""

from __future__ import annotations

import math
import threading
import time
from collections import deque


class RateLimiter:
    """Sliding-window limiter keyed by (bucket, client).

    State is in-process: each API replica enforces its own limit. Use a shared store
    (e.g. Redis) or a gateway limit if the API is scaled to several replicas.
    """

    def __init__(self, max_keys: int = 10_000, clock=time.monotonic):
        self._hits: dict[tuple[str, str], deque[float]] = {}
        self._lock = threading.Lock()
        self._max_keys = max_keys
        self._clock = clock

    def hit(self, bucket: str, client: str, limit: int, window: float) -> tuple[bool, int, int]:
        """Record a request. Returns (allowed, remaining, retry_after_seconds)."""
        now = self._clock()
        with self._lock:
            key = (bucket, client)
            hits = self._hits.get(key)
            if hits is None:
                if len(self._hits) >= self._max_keys:
                    self._evict(now, window)
                hits = self._hits[key] = deque()
            while hits and hits[0] <= now - window:
                hits.popleft()
            if len(hits) >= limit:
                retry = max(1, math.ceil(hits[0] + window - now))
                return False, 0, retry
            hits.append(now)
            return True, limit - len(hits), 0

    def _evict(self, now: float, window: float) -> None:
        stale = [k for k, v in self._hits.items() if not v or v[-1] <= now - window]
        for key in stale:
            del self._hits[key]
        if len(self._hits) >= self._max_keys:  # still full: drop the oldest half
            for key in sorted(self._hits, key=lambda k: self._hits[k][-1])[: self._max_keys // 2]:
                del self._hits[key]


SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Resource-Policy": "same-site",
    "Permissions-Policy": "geolocation=(), camera=(), microphone=()",
}
# The interactive docs load Swagger UI assets from a CDN, so they get a relaxed policy.
API_CSP = "default-src 'none'; frame-ancestors 'none'"
