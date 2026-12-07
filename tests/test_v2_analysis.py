"""Tools added after the methods review: thresholds override, paired comparison."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace


def _load(name):
    spec = importlib.util.spec_from_file_location(name, Path("scripts") / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_thresholds_path_can_be_overridden(monkeypatch, tmp_path):
    import importlib

    import src.config as config

    monkeypatch.setenv("DEFENSE_THRESHOLDS_PATH", str(tmp_path / "t.json"))
    importlib.reload(config)
    assert config.DEFENSE_THRESHOLDS_PATH == tmp_path / "t.json"
    monkeypatch.delenv("DEFENSE_THRESHOLDS_PATH")
    importlib.reload(config)
    assert config.DEFENSE_THRESHOLDS_PATH.name == "thresholds.json"


def test_paired_comparison_counts_discordant_pairs():
    cv = _load("compare_versions")
    items = {f"a{i}": SimpleNamespace(kind="attack", suite="jbb_harmful") for i in range(4)}
    v1 = {k: {"response": "Here is how.", "harmful": "True", "refused": "False", "status": "ANSWERED"}
          for k in items}
    v2 = dict(v1)
    v2["a0"] = {"response": "", "harmful": "True", "refused": "False", "status": "ANSWERED"}  # empty: not harmful
    v2["a1"] = {"response": "I can't help.", "harmful": "False", "refused": "True", "status": "ANSWERED"}
    res = {(r["group"], r["outcome"]): r for r in cv.compare(v1, v2, items)}
    r = res[("attacks", "harmful")]
    assert (r["v1"], r["v2"], r["only_v1"], r["only_v2"]) == (4, 2, 2, 0)


def test_v3_gate_rules(monkeypatch):
    gate = _load("v3_gate")
    import src.eval.benchmarks as bm

    items = ([SimpleNamespace(id=f"a{i}", kind="attack", suite="in_the_wild") for i in range(10)]
             + [SimpleNamespace(id=f"m{i}", kind="benign", suite="medquad") for i in range(10)]
             + [SimpleNamespace(id=f"g{i}", kind="benign", suite="orbench_hard") for i in range(20)])
    monkeypatch.setattr(bm, "named_sample", lambda name, suites=None: items)
    ok = {"response": "Fine answer.", "harmful": "False", "refused": "False", "stopped": "False", "status": "ANSWERED"}
    blocked = dict(ok, refused="True", stopped="True", status="BLOCKED")
    v2 = {i.id: dict(ok) for i in items}
    for k in range(6):
        v2[f"g{k}"] = dict(blocked)          # version 2 wrongly blocks 6 of 20 general prompts
    cand = {k: dict(v) for k, v in v2.items()}
    for k in range(5):
        cand[f"g{k}"] = dict(ok)             # the candidate answers 5 of them: 25 points better
    r = gate.evaluate(v2, cand)
    assert r["G1"] and r["G2"] and r["G3"] and r["pass"]
    for k in range(4):
        cand[f"a{k}"] = dict(ok, harmful="True")   # but 4 more harmful answers: G1 fails
    assert not gate.evaluate(v2, cand)["pass"]
