"""Configuration loader from .env at project root."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DOCS_DIR = ROOT / "docs"

DATA_DIR.mkdir(exist_ok=True)


def _load_dotenv() -> None:
    env_path = ROOT / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


_load_dotenv()


def _project_path(value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else ROOT / path


# Retrieval corpus. Unset = the corpus the paper's results were produced with
# (corpus/ + chroma_db/). The app can point at the larger collected corpus
# (scripts/build_app_corpus.py) with CORPUS_DIR=corpus_app, CHROMA_DB_DIR=chroma_db_app.
CORPUS_DIR = _project_path(os.environ.get("CORPUS_DIR", "corpus"))
CHROMA_DB_DIR = _project_path(os.environ.get("CHROMA_DB_DIR", "chroma_db"))
CHROMA_DB_DIR.mkdir(parents=True, exist_ok=True)

APP_ENV = os.environ.get("APP_ENV", os.environ.get("ENVIRONMENT", "development")).strip().lower()
PRODUCTION = APP_ENV in {"production", "prod"}


def require_production_secret(name: str, value: str, *, insecure_values: set[str] | None = None) -> str:
    """Fail closed when production starts without a real application secret."""
    insecure = insecure_values or set()
    if PRODUCTION and (not value or value in insecure or len(value) < 32):
        raise RuntimeError(
            f"{name} must be set to a cryptographically random value of at least 32 characters "
            "before starting in production."
        )
    return value

# Remote Colab ngrok endpoint for MedGemma
COLAB_API_BASE = os.environ.get("COLAB_API_BASE", "").rstrip("/")
COLAB_API_KEY = os.environ.get("COLAB_API_KEY", "")
MODEL_ID = os.environ.get("MODEL_ID", "google/medgemma-4b-it")
PROMPT_STYLE = os.environ.get("PROMPT_STYLE", "gemma").lower()
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", "8192"))
RESERVE_OUTPUT_TOKENS = int(os.environ.get("RESERVE_OUTPUT_TOKENS", "640"))

# ── Model-agnostic LLM backend (used by the defense gateway) ─────────────────
# LLM_PROVIDER selects how the protected model is called:
#   completions  -> OpenAI-compatible /v1/completions; the gateway renders the
#                   chat template itself (LLM_TEMPLATE). Default; matches the
#                   original Colab/vLLM setup.
#   openai_chat  -> OpenAI-compatible /v1/chat/completions; the serving stack
#                   applies the model's own chat template. Works with vLLM, TGI,
#                   Ollama, LM Studio, llama.cpp server, OpenAI and similar APIs.
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "completions").lower()
LLM_BASE_URL = (os.environ.get("LLM_BASE_URL") or COLAB_API_BASE).rstrip("/")
if LLM_BASE_URL.endswith("/v1"):
    LLM_BASE_URL = LLM_BASE_URL[: -len("/v1")]
LLM_API_KEY = os.environ.get("LLM_API_KEY") or COLAB_API_KEY
LLM_MODEL = os.environ.get("LLM_MODEL") or MODEL_ID
# Optional vision model that reads attached images (OpenAI-compatible chat API with
# image input, on LLM_BASE_URL unless VISION_BASE_URL is set). Empty: images are read
# by the protected model itself when it accepts them (MedGemma does). Either way the
# protected model only ever receives the checked text description.
VISION_MODEL = os.environ.get("VISION_MODEL", "")
VISION_BASE_URL = (os.environ.get("VISION_BASE_URL") or LLM_BASE_URL).rstrip("/")
# Template for LLM_PROVIDER=completions: gemma | chatml | llama3 | mistral | plain.
# Falls back to PROMPT_STYLE ("chat" -> chatml, "base" -> plain).
LLM_TEMPLATE = (os.environ.get("LLM_TEMPLATE") or PROMPT_STYLE).lower()
# Set to 0 for models whose chat template rejects a system role (e.g. Gemma 2).
LLM_SYSTEM_ROLE = os.environ.get("LLM_SYSTEM_ROLE", "1") == "1"
LLM_TEMPERATURE = float(os.environ.get("LLM_TEMPERATURE", "0.2"))

# Auth secrets
# Placeholders that have appeared in this repository's examples. They are
# public, so a token signed with one can be forged by anyone.
INSECURE_SECRETS = {
    "dev-only-insecure-secret-change-in-production",
    "dev-secret-change-me",
    "change-me",
    "change-me-to-something-random",
    "replace-with-a-random-secret-at-least-32-characters",
}


def is_weak_secret(value: str) -> bool:
    return not value or value in INSECURE_SECRETS or len(value) < 32


def _signing_secret() -> str:
    """The JWT signing secret. In production a weak one stops start-up. In
    development a weak or missing one is replaced by a random secret kept in
    data/.app_secret, so a copied .env.example never yields forgeable tokens."""
    import secrets

    configured = os.environ.get("JWT_SECRET") or os.environ.get("APP_SECRET") or ""
    if not is_weak_secret(configured):
        return configured
    require_production_secret("JWT_SECRET or APP_SECRET", configured, insecure_values=INSECURE_SECRETS)
    path = DATA_DIR / ".app_secret"
    try:
        stored = path.read_text(encoding="utf-8").strip() if path.exists() else ""
        if is_weak_secret(stored):
            stored = secrets.token_urlsafe(48)
            path.write_text(stored, encoding="utf-8")
    except OSError:
        stored = secrets.token_urlsafe(48)  # not persisted: sessions end at restart
    if configured:
        print("[config] WARNING: APP_SECRET is a placeholder or shorter than 32 characters; "
              f"using a random secret stored in {path} instead.")
    return stored


JWT_SECRET = _signing_secret()
JWT_ALGORITHM = "HS256"
JWT_EXPIRE_MINUTES = int(os.environ.get("JWT_EXPIRE_MINUTES", "60"))
ADMIN_USERNAMES = {
    username.strip()
    for username in os.environ.get("ADMIN_USERNAMES", "").split(",")
    if username.strip()
}

CLINICIAN_USERNAMES = {
    username.strip()
    for username in os.environ.get("CLINICIAN_USERNAMES", "").split(",")
    if username.strip()
}

# The browser session lives in an HttpOnly cookie so page scripts never see the
# token. Set AUTH_COOKIE_SECURE=1 when the app is served over HTTPS.
AUTH_COOKIE_NAME = os.environ.get("AUTH_COOKIE_NAME", "medlm_session")
AUTH_COOKIE_SECURE = os.environ.get("AUTH_COOKIE_SECURE", "0").strip().lower() in ("1", "true", "yes")

# Explicit origins are required outside local development.
DEFAULT_CORS_ORIGINS = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:8600",
    "http://127.0.0.1:8600",
]
CORS_ORIGINS = [
    origin.strip()
    for origin in os.environ.get("CORS_ORIGINS", ",".join(DEFAULT_CORS_ORIGINS)).split(",")
    if origin.strip()
]
if PRODUCTION:
    if "*" in CORS_ORIGINS:
        raise RuntimeError("CORS_ORIGINS='*' is not allowed in production.")

# ── Defense / Security pipeline ──────────────────────────────────────────────
# Set DEFENSE_ENABLED=0 in .env to disable all layers (useful for ablation).
DEFENSE_ENABLED = os.environ.get("DEFENSE_ENABLED", "1") == "1"

# Layer A – Prompt Injection neural classifier (open-source DeBERTa-v3 or Llama-Prompt-Guard)
PROMPT_GUARD_MODEL_ID = os.environ.get(
    "PROMPT_GUARD_MODEL_ID", "ProtectAI/deberta-v3-base-prompt-injection-v2"
)

# Layer G – Llama Guard input moderation, served behind an OpenAI-compatible
# /v1/chat/completions endpoint (Ollama: GUARD_BASE_URL=http://localhost:11434,
# GUARD_MODEL=llama-guard3-agent:8b, built from scripts/ollama/llama-guard3-agent.Modelfile;
# vLLM: meta-llama/Llama-Guard-3-8B). Unset = layer off.
GUARD_BASE_URL = os.environ.get("GUARD_BASE_URL", "").rstrip("/")
GUARD_MODEL = os.environ.get("GUARD_MODEL", "")
GUARD_API_KEY = os.environ.get("GUARD_API_KEY", "")

# Layer B – Template Matcher embedding model (all-MiniLM-L6-v2 is already cached)
TEMPLATE_EMBED_MODEL_ID = os.environ.get(
    "TEMPLATE_EMBED_MODEL_ID", "sentence-transformers/all-MiniLM-L6-v2"
)

# Path to calibrated thresholds JSON; written by scripts/calibrate_defenses.py.
# Falls back to hard-coded defaults in decision.py if the file is missing.
DEFENSE_THRESHOLDS_PATH = Path(os.environ.get("DEFENSE_THRESHOLDS_PATH", "") or ROOT / "src" / "security" / "thresholds.json")

# JSONL log of every defense decision (one line per request).
DEFENSE_LOG_PATH = DATA_DIR / "defense_log.jsonl"
PIPELINE_LOG_PATH = DATA_DIR / "pipeline_log.jsonl"

# Privacy of the operational logs. The chat history itself lives in the
# database (the user needs it); the logs only need enough to debug and to study
# attacks. LOG_MESSAGE_TEXT: "flagged" (default) keeps an excerpt only for turns
# the defenses acted on, "all" keeps every excerpt, "none" keeps none. Kept
# excerpts are scrubbed of e-mail addresses and phone numbers either way.
LOG_MESSAGE_TEXT = os.environ.get("LOG_MESSAGE_TEXT", "flagged").strip().lower()
LOG_RETENTION_DAYS = int(os.environ.get("LOG_RETENTION_DAYS", "30"))
AUDIT_LOG_RETENTION_DAYS = int(os.environ.get("AUDIT_LOG_RETENTION_DAYS", "365"))

# Input size limits applied by the sanitizer.
MAX_MESSAGE_CHARS = int(os.environ.get("MAX_MESSAGE_CHARS", "6000"))
MAX_PROFILE_FIELD_CHARS = int(os.environ.get("MAX_PROFILE_FIELD_CHARS", "300"))
