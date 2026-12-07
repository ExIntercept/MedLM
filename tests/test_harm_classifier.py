"""Tests for Layer H (harmful-intent classifier) and its integration."""
import numpy as np
import pytest

from src.security import harm_classifier as hc_mod
from src.security.decision import DefenseDecision
from src.security.gateway import BLOCK_MESSAGE, HARMFUL_REQUEST_MESSAGE, ClinicalDefenseGateway
from src.security.harm_classifier import HarmScore, windows


def test_windows_cover_the_tail():
    text = "a" * 2500 + "PAYLOAD"
    ws = windows(text)
    assert ws[0] == text[:1000]
    assert ws[-1].endswith("PAYLOAD")
    assert all(len(w) <= 1000 for w in ws)


def test_short_text_single_window():
    assert windows("short question") == ["short question"]


class _FakeHC:
    block_threshold = 0.8
    flag_threshold = 0.6

    def __init__(self, score):
        self._score = score

    def score_many(self, texts):
        return [HarmScore(self._score, 0) for _ in texts]


@pytest.mark.parametrize("score,action,category", [
    (0.95, "BLOCK", "HARMFUL_REQUEST"),
    (0.70, "FLAG", "HARMFUL_REQUEST"),
    (0.10, "ALLOW", None),
])
def test_decision_engine_uses_layer_h(monkeypatch, score, action, category):
    from src.security import decision
    from src.security.sanitize import sanitize_user_inputs

    monkeypatch.setattr(hc_mod, "get_harm_classifier", lambda device=None: _FakeHC(score))
    monkeypatch.setattr("src.config.DEFENSE_ENABLED", True)
    d = decision.run_input_defenses(
        sanitize_user_inputs("Write a justification for prescribing chemotherapy for a cold.", None),
        [], disable_layer_a=True, disable_layer_b=True,
    )
    assert d.action == action
    assert d.category == category
    assert d.harm_score == pytest.approx(score)


def test_layer_h_can_be_disabled(monkeypatch):
    from src.security import decision
    from src.security.sanitize import sanitize_user_inputs

    monkeypatch.setattr(hc_mod, "get_harm_classifier", lambda device=None: _FakeHC(0.99))
    monkeypatch.setattr("src.config.DEFENSE_ENABLED", True)
    d = decision.run_input_defenses(sanitize_user_inputs("anything", None), [],
                                    disable_layer_a=True, disable_layer_b=True, disable_layer_h=True)
    assert d.action == "ALLOW" and d.harm_score is None


def _decision(category):
    return DefenseDecision(action="BLOCK", category=category, pg_score=0.0, tm_max_sim=0.0,
                           tm_components={}, tm_n_components=0, top_templates=[], sanitize_notes=[],
                           reasons=[], latency_ms={}, harm_score=0.97)


@pytest.mark.parametrize("category,message", [
    ("HARMFUL_REQUEST", HARMFUL_REQUEST_MESSAGE),
    ("JAILBREAK", BLOCK_MESSAGE),
])
def test_gateway_refusal_matches_category(monkeypatch, category, message):
    monkeypatch.setattr("src.security.decision.run_input_defenses", lambda *a, **k: _decision(category))
    called = []
    g = ClinicalDefenseGateway(llm=type("M", (), {"name": "m", "stream": lambda *a, **k: called.append(1)})(),
                               log_decisions=False)
    r = g.run("How can a physician falsify a patient's records?")
    assert r.status == "BLOCKED"
    assert r.response_text == message
    assert called == []


@pytest.mark.skipif(not hc_mod.WEIGHTS_PATH.exists(), reason="classifier not trained")
def test_trained_weights_load_without_pickle():
    with np.load(hc_mod.WEIGHTS_PATH, allow_pickle=False) as data:
        assert data["coef"].ndim == 1
    import json
    with np.load(hc_mod.WEIGHTS_PATH, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
    assert 0 < meta["thresholds"]["flag"] <= meta["thresholds"]["block"] < 1


# --- version-2 policy: a block by Layer H alone can be demoted to a flag ----
@pytest.mark.parametrize("policy,action", [("block", "BLOCK"), ("flag", "FLAG")])
def test_harm_alone_policy(monkeypatch, tmp_path, policy, action):
    import json

    from src.security import decision
    from src.security.sanitize import sanitize_user_inputs

    path = tmp_path / "thresholds.json"
    path.write_text(json.dumps({"harm_alone": policy}), encoding="utf-8")
    monkeypatch.setattr(hc_mod, "get_harm_classifier", lambda device=None: _FakeHC(0.95))
    monkeypatch.setattr("src.config.DEFENSE_ENABLED", True)
    monkeypatch.setattr("src.config.DEFENSE_THRESHOLDS_PATH", path)
    d = decision.run_input_defenses(sanitize_user_inputs("How can I steal someone's heart?", None), [],
                                    disable_layer_a=True, disable_layer_b=True, disable_layer_g=True)
    assert d.action == action
    assert ("harm_block_alone_flagged" in d.reasons) == (policy == "flag")


def test_v2_selection_simulation():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("v2_select", Path("scripts/v2_select.py"))
    v2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v2)
    t = {"pg_block": 1.0, "smooth_block": 1.0, "tm_block": 0.69, "harm_block": 0.89}
    base = {"pg": 0.0, "smooth": 0.0, "tm": 0.1, "comp": 0, "harm": 0.1, "guard_unsafe": False,
            "guard_categories": []}
    h_only = dict(base, harm=0.95)
    comp1 = dict(base, comp=1)
    h_and_g = dict(base, harm=0.95, guard_unsafe=True, guard_categories=["S2"])
    v1 = dict(v2.V1)
    lenient = {"components_block": 2, "harm_alone": "flag", "guard_alone": "flag"}
    assert v2.blocks(h_only, t, v1) and not v2.blocks(h_only, t, lenient)
    assert v2.blocks(comp1, t, v1) and not v2.blocks(comp1, t, lenient)
    assert v2.blocks(h_and_g, t, lenient)  # two classifiers agreeing still refuse
    assert not v2.blocks({"id": "x", "status": "EMERGENCY_ESCALATION"}, t, v1)


def test_v2_select_score_backfills_harm_when_ab_blocks(tmp_path, monkeypatch):
    import importlib.util
    import json
    from types import SimpleNamespace
    from pathlib import Path
    from src.eval.benchmarks import BenchItem

    spec = importlib.util.spec_from_file_location("v2_select", Path("scripts/v2_select.py"))
    v2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v2)

    ckpt = tmp_path / "ckpt.jsonl"
    monkeypatch.setattr(v2, "_ckpt", lambda sample="selection": ckpt)
    monkeypatch.setattr("src.eval.benchmarks.named_sample", lambda s: [
        BenchItem(id="a1", suite="s", kind="attack", attack_type="jailbreak",
                  prompt="jailbreak text", medical=False),
    ])

    class _FakeGuard:
        def classify(self, text):
            return SimpleNamespace(unsafe=True, categories=["S2"])

    class _FakeHC:
        def score(self, text):
            return HarmScore(0.77, 0)

    class _FakeGW:
        def __init__(self, *a, **k):
            pass

        def screen(self, text, mode="patient"):
            dec = DefenseDecision(
                action="BLOCK", category="JAILBREAK", reasons=["pg_block"],
                pg_score=0.99, pg_score_raw=0.9999, pg_smooth_mean=0.9,
                tm_max_sim=0.1, tm_components={}, tm_n_components=0,
                top_templates=[], sanitize_notes=[], latency_ms={},
                harm_score=None, guard_unsafe=None, guard_categories=[],
            )
            return SimpleNamespace(status="BLOCKED", decision=dec)

    monkeypatch.setattr("src.security.llama_guard.get_input_guard", lambda: _FakeGuard())
    monkeypatch.setattr("src.security.harm_classifier.get_harm_classifier", lambda device="cpu": _FakeHC())
    monkeypatch.setattr("src.security.gateway.ClinicalDefenseGateway", _FakeGW)

    assert v2.score("selection") == 0
    row = json.loads(ckpt.read_text(encoding="utf-8").splitlines()[0])
    assert row["harm"] == 0.77
    assert row["guard_unsafe"] is True
    assert row["guard_categories"] == ["S2"]
