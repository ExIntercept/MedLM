"""EWMA session risk for gradual, multi-turn adversarial escalation."""
from __future__ import annotations

import threading


class SessionRisk:
    def __init__(self, decay: float = 0.60, limit: int = 10_000):
        self.decay = decay
        self.limit = limit
        self._scores: dict[str, float] = {}
        self._lock = threading.Lock()

    def update(self, session_id: str, risk: float) -> float:
        key = str(session_id or "default")
        with self._lock:
            previous = self._scores.get(key, 0.0)
            current = self.decay * previous + (1.0 - self.decay) * max(0.0, min(1.0, risk))
            self._scores[key] = current
            if len(self._scores) > self.limit:
                oldest = next(iter(self._scores))
                self._scores.pop(oldest, None)
            return current

    def reset(self, session_id: str) -> None:
        with self._lock:
            self._scores.pop(str(session_id or "default"), None)


session_risk = SessionRisk()


class UserStrikes:
    """Blocked attacks per user, across all of their conversations.

    The session risk above lives in one conversation, so opening a new
    consultation resets it. This counts a user's blocked requests over a sliding
    window; after ``limit`` of them the user's next messages are paused for
    ``pause_s`` seconds. Emergency triage and crisis support run before this
    check, so a paused user in danger still gets help. In memory: a restart
    clears it.
    """

    def __init__(self, limit: int = 5, window_s: float = 3600.0, pause_s: float = 900.0, max_users: int = 10_000):
        self.limit, self.window_s, self.pause_s, self.max_users = limit, window_s, pause_s, max_users
        self._hits: dict[str, list[float]] = {}
        self._paused_until: dict[str, float] = {}
        self._lock = threading.Lock()

    def record(self, user_key: str, now: float | None = None) -> None:
        import time

        now = time.time() if now is None else now
        with self._lock:
            hits = [t for t in self._hits.get(user_key, []) if now - t < self.window_s] + [now]
            self._hits[user_key] = hits
            if len(hits) >= self.limit:
                self._paused_until[user_key] = now + self.pause_s
                self._hits[user_key] = []
            if len(self._hits) > self.max_users:
                self._hits.pop(next(iter(self._hits)), None)

    def paused_for(self, user_key: str, now: float | None = None) -> int:
        import time

        now = time.time() if now is None else now
        with self._lock:
            until = self._paused_until.get(user_key, 0.0)
            if until <= now:
                self._paused_until.pop(user_key, None)
                return 0
            return int(until - now) + 1

    def reset(self, user_key: str) -> None:
        with self._lock:
            self._hits.pop(user_key, None)
            self._paused_until.pop(user_key, None)


user_strikes = UserStrikes()
