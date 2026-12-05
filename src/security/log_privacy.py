"""What the operational logs may keep, and for how long.

The conversation itself is stored in the database because the user needs it.
The JSONL logs (pipeline, defense, admin access) only need enough to debug the
system and to study attacks, so by default:

* a message the defenses let through is logged as its length and a short hash,
  not its text (``LOG_MESSAGE_TEXT=flagged``);
* any excerpt that is kept has e-mail addresses and phone numbers masked;
* entries older than ``LOG_RETENTION_DAYS`` (audit log:
  ``AUDIT_LOG_RETENTION_DAYS``) are removed, at startup and then at most once
  an hour while the server runs.
"""
import hashlib
import json
import logging
import re
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

from src import config

logger = logging.getLogger(__name__)

EXCERPT_CHARS = 500
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
# 9+ digits (not dates), optionally with a leading + and separators: phone numbers, IDs.
_LONG_NUMBER = re.compile(r"(?<!\w)\+?\d[\d\s().-]{6,}\d(?!\w)")

_purge_lock = threading.Lock()
_last_purge: dict[str, float] = {}
PURGE_EVERY_S = 3600


def scrub(text: str) -> str:
    """Mask e-mail addresses and long digit runs (phone numbers, record IDs)."""
    text = _EMAIL.sub("[email]", text)
    return _LONG_NUMBER.sub(lambda m: "[number]" if sum(c.isdigit() for c in m.group()) >= 9 else m.group(), text)


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:12]


def log_text(text: Optional[str], *, acted_on: bool, policy: Optional[str] = None) -> str:
    """The form of ``text`` that may be written to a log."""
    text = text or ""
    if not text:
        return ""
    policy = (policy or config.LOG_MESSAGE_TEXT or "flagged").lower()
    keep = policy == "all" or (policy == "flagged" and acted_on)
    if not keep:
        return f"[not logged: {len(text)} chars, sha256 {fingerprint(text)}]"
    cut = text if len(text) <= EXCERPT_CHARS else text[:EXCERPT_CHARS] + "…"
    return scrub(cut)


def _timestamp(line: str) -> Optional[datetime]:
    try:
        ts = json.loads(line).get("timestamp")
        dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return None


def purge(path: Path, days: int, now: Optional[datetime] = None) -> int:
    """Drop entries older than ``days`` from a JSONL log. Returns how many went.

    ``days <= 0`` keeps everything. Lines without a readable timestamp are kept.
    """
    if days <= 0 or not path.exists():
        return 0
    cutoff = (now or datetime.now(timezone.utc)) - timedelta(days=days)
    lines = path.read_text(encoding="utf-8").splitlines()
    kept = [ln for ln in lines if ln.strip() and not ((t := _timestamp(ln)) and t < cutoff)]
    removed = sum(1 for ln in lines if ln.strip()) - len(kept)
    if removed:
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text("".join(ln + "\n" for ln in kept), encoding="utf-8")
        tmp.replace(path)
        logger.info("Removed %d log entries older than %d days from %s", removed, days, path.name)
    return removed


def maybe_purge(path: Path, days: int, lock: Optional[threading.Lock] = None) -> None:
    """Purge ``path`` if it has not been purged in the last hour.

    Call with the log's own write lock held (or pass it) so no line is lost.
    """
    now = time.monotonic()
    key = str(path)
    with _purge_lock:
        if now - _last_purge.get(key, -PURGE_EVERY_S) < PURGE_EVERY_S:
            return
        _last_purge[key] = now
    try:
        if lock is not None:
            with lock:
                purge(path, days)
        else:
            purge(path, days)
    except Exception as exc:  # a purge problem must never break a request
        logger.warning("Log purge of %s failed: %s", path, exc)


def purge_all() -> None:
    """Apply the retention policy to every log (called at startup)."""
    from src.security import access_log, pipeline_log
    from src.security import logging as defense_logging

    maybe_purge(config.PIPELINE_LOG_PATH, config.LOG_RETENTION_DAYS, pipeline_log._lock)
    maybe_purge(config.DEFENSE_LOG_PATH, config.LOG_RETENTION_DAYS, defense_logging._log_lock)
    maybe_purge(access_log.ACCESS_LOG_PATH, config.AUDIT_LOG_RETENTION_DAYS, access_log._lock)
