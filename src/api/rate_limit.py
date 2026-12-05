"""Per-user limit on chat turns, so one account cannot monopolise the GPU.

``CHAT_RATE_LIMIT`` is "<turns>/<seconds>" (default "20/300": twenty messages
in five minutes, far above what a person types). "0" switches it off. In
memory: a restart clears it.
"""
import os
import threading
import time
from typing import Optional


def _parse(spec: str) -> tuple[int, float]:
    spec = (spec or "").strip()
    if spec in ("", "0", "off"):
        return 0, 0.0
    turns, _, seconds = spec.partition("/")
    return int(turns), float(seconds or 60)


class SlidingWindow:
    def __init__(self, limit: int, window_s: float, max_keys: int = 10_000):
        self.limit, self.window_s, self.max_keys = limit, window_s, max_keys
        self._hits: dict[str, list[float]] = {}
        self._lock = threading.Lock()

    def hit(self, key: str, now: Optional[float] = None) -> int:
        """Count one request. Returns 0 if allowed, else seconds to wait."""
        if self.limit <= 0:
            return 0
        now = time.time() if now is None else now
        with self._lock:
            recent = [t for t in self._hits.get(key, []) if now - t < self.window_s]
            if len(recent) >= self.limit:
                self._hits[key] = recent
                return int(self.window_s - (now - recent[0])) + 1
            recent.append(now)
            self._hits[key] = recent
            if len(self._hits) > self.max_keys:
                self._hits.pop(next(iter(self._hits)), None)
            return 0


chat_limiter = SlidingWindow(*_parse(os.environ.get("CHAT_RATE_LIMIT", "20/300")))
