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
