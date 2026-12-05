"""Thread-safe JSONL defense decision logger."""
import json
import logging
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from src import config
from src.security import log_privacy
from src.security.decision import DefenseDecision

logger = logging.getLogger(__name__)
_log_lock = threading.Lock()


def log_decision(
    decision: DefenseDecision,
    conversation_id: Optional[int],
    user_id: Optional[int],
    message_detector_text: str,
) -> None:
    """Append one JSON line per request to config.DEFENSE_LOG_PATH.

    Never logs HF_TOKEN, API keys, or full profile field values.
    Logs profile field names with scores only.
    """
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "conversation_id": conversation_id,
        "user_id": user_id,
        "action": decision.action,
        "category": decision.category,
        "pg_score": decision.pg_score,
        "tm_max_sim": round(decision.tm_max_sim, 4),
        "tm_n_components": decision.tm_n_components,
        "harm_score": decision.harm_score,
        "top_templates": decision.top_templates[:3],
        "sanitize_notes": decision.sanitize_notes,
        "reasons": decision.reasons,
        "latency_ms": decision.latency_ms,
        "message_excerpt": log_privacy.log_text(message_detector_text,
                                                acted_on=decision.action not in ("ALLOW", "ALLOWED")),
    }
    log_privacy.maybe_purge(config.DEFENSE_LOG_PATH, config.LOG_RETENTION_DAYS, _log_lock)
    with _log_lock:
        try:
            config.DEFENSE_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(config.DEFENSE_LOG_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        except Exception as exc:
            logger.error("Failed to write defense log to %s: %s", config.DEFENSE_LOG_PATH, exc)
