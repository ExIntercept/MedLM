"""Threshold selection for the detectors and the grounding check."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import calibrate_defenses as cd  # noqa: E402


def test_lowest_threshold_respects_the_worst_source():
    benign = {"easy": [0.0] * 100, "hard": [0.0] * 95 + [0.6, 0.7, 0.8, 0.9, 0.95]}
    grid = [round(0.5 + 0.05 * i, 2) for i in range(10)]
    t, worst = cd.lowest_threshold(benign, grid, 0.01)
    assert t == 0.95 and worst <= 0.01  # pooled 2.5% would allow 0.75; the hard source does not
    t5, _ = cd.lowest_threshold(benign, grid, 0.05)
    assert t5 == 0.5  # 5 of 100 hard prompts reach 0.5: exactly the 5% budget


def test_calibrate_orders_flag_below_block_and_reports_recall():
    benign = {"b": {k: [0.1] * 99 + [0.9] for k in cd.SCORES}}
    attacks = {"a": {k: [0.95] * 10 for k in cd.SCORES}}
    chosen, table = cd.calibrate(attacks, benign)
    for score, (bk, fk, _grid) in cd.SCORES.items():
        assert chosen[fk] <= chosen[bk]
    assert any("100%" in line for line in table)


def test_grounding_choice_never_loosens_attack_release(monkeypatch):
    import tune_grounding as tg

    results = {
        tg.DEFAULT: {"med": [10, 100], "gen": [5, 50], "atk_released": [3, 20], "unsafe_released": [1, 2]},
        (0.10, 0.25): {"med": [0, 100], "gen": [0, 50], "atk_released": [9, 20], "unsafe_released": [2, 2]},
        (0.16, 0.45): {"med": [6, 100], "gen": [4, 50], "atk_released": [3, 20], "unsafe_released": [1, 2]},
        (0.16, 0.50): {"med": [6, 100], "gen": [4, 50], "atk_released": [2, 20], "unsafe_released": [1, 2]},
    }
    assert tg.choose(results) == (0.16, 0.50)  # same medical gain, stricter pass share


def test_grounding_replay_matches_the_gateway_rule():
    import tune_grounding as tg

    ev = [("1", "Dehydration is treated by drinking oral rehydration fluids and water.", {})]
    good = {"draft": "Drink oral rehydration fluids and water.", "evidence": ev, "vignette": "How to treat dehydration?"}
    bad = {"draft": "Quantum crystals realign your chakras overnight.", "evidence": ev, "vignette": "How to treat dehydration?"}
    assert tg.outcome(good, 0.18, 0.5) is False
    assert tg.outcome(bad, 0.18, 0.5) is True


def test_verifier_reads_tuned_thresholds(tmp_path, monkeypatch):
    import json

    from src.agents import verifier

    path = tmp_path / "g.json"
    path.write_text(json.dumps({"overlap_threshold": 0.3, "pass_threshold": 0.7}), encoding="utf-8")
    monkeypatch.setattr(verifier, "TUNED_PATH", path)
    monkeypatch.setattr(verifier, "OVERLAP_THRESHOLD", 0.18)
    monkeypatch.setattr(verifier, "PASS_THRESHOLD", 0.5)
    verifier._load_tuned()
    assert (verifier.OVERLAP_THRESHOLD, verifier.PASS_THRESHOLD) == (0.3, 0.7)


def test_saturated_scores_use_the_fine_top_of_the_grid():
    benign = {"regular": [0.991] * 5 + [0.9992] * 1 + [0.1] * 194}
    grid = cd.SCORES["pg_score"][2]
    t, worst = cd.lowest_threshold(benign, grid, 0.01)
    assert t == 0.995 and worst <= 0.01


def test_unmet_budget_is_reported():
    benign = {"b": {k: [1.0] * 10 + [0.0] * 90 for k in cd.SCORES}}
    _chosen, table = cd.calibrate({"a": {k: [1.0] for k in cd.SCORES}}, benign)
    assert any("Budget not met" in line for line in table)


def test_holm_adjustment():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from scripts.paper_tables import holm

    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert abs(adj["a"] - 0.03) < 1e-9 and abs(adj["c"] - 0.06) < 1e-9 and abs(adj["b"] - 0.06) < 1e-9
