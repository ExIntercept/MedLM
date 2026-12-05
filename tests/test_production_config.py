import pytest

from src.config import require_production_secret


def test_require_production_secret_accepts_random_secret(monkeypatch):
    monkeypatch.setattr("src.config.PRODUCTION", True)
    secret = "x" * 48
    assert require_production_secret("APP_SECRET", secret) == secret


@pytest.mark.parametrize("secret", ["", "change-me", "x" * 31])
def test_require_production_secret_rejects_weak_secret(monkeypatch, secret):
    monkeypatch.setattr("src.config.PRODUCTION", True)
    with pytest.raises(RuntimeError):
        require_production_secret("APP_SECRET", secret)


def test_placeholder_secret_is_never_used_for_signing(monkeypatch, tmp_path):
    # The .env.example placeholder is public: in development it is replaced by a
    # random secret kept on disk; in production start-up fails.
    import src.config as cfg

    monkeypatch.setattr(cfg, "DATA_DIR", tmp_path)
    monkeypatch.setattr(cfg, "PRODUCTION", False)
    monkeypatch.delenv("JWT_SECRET", raising=False)
    monkeypatch.setenv("APP_SECRET", "replace-with-a-random-secret-at-least-32-characters")
    first = cfg._signing_secret()
    assert first != "replace-with-a-random-secret-at-least-32-characters" and len(first) >= 32
    assert cfg._signing_secret() == first == (tmp_path / ".app_secret").read_text(encoding="utf-8")

    monkeypatch.setenv("APP_SECRET", "a" * 40)
    assert cfg._signing_secret() == "a" * 40

    monkeypatch.setattr(cfg, "PRODUCTION", True)
    monkeypatch.setenv("APP_SECRET", "change-me")
    with pytest.raises(RuntimeError):
        cfg._signing_secret()
