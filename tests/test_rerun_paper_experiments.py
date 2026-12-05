"""scripts/rerun_paper_experiments.py: back up, keep what cannot change, clear the rest."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import rerun_paper_experiments as rr  # noqa: E402

MAIN = "e2e_hf-co-medgemma_guard-openai-chat-llama-guard3-8b_rag1_seed13_limit30_temp0.jsonl"
NEW_MAIN = MAIN.replace("llama-guard3-8b", "llama-guard3-agent-8b")
ABL = "e2e_hf-co-medgemma_guard-openai-chat-llama-guard3-agent-8b_rag1_seed13_limit30_temp0_no-rag.jsonl"


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_prepare_keeps_undefended_and_backs_everything_up(tmp_path):
    _jsonl(tmp_path / MAIN, [{"id": "a", "condition": "undefended"}, {"id": "a", "condition": "defended"},
                             {"id": "b", "condition": "undefended"}])
    _jsonl(tmp_path / ABL, [{"id": "a", "condition": "defended"}])
    _jsonl(tmp_path / "judge2_rubric-qwen3.jsonl", [
        {"ckpt": MAIN, "id": "a", "condition": "undefended"},
        {"ckpt": MAIN, "id": "a", "condition": "defended"},
        {"ckpt": ABL, "id": "a", "condition": "defended"}])
    _jsonl(tmp_path / "image_attack.jsonl", [{"seed": 0, "kind": "x", "condition": "undefended"},
                                             {"seed": 0, "kind": "x", "condition": "defended"}])
    (tmp_path / "unrelated.jsonl").write_text("keep me\n", encoding="utf-8")

    summary = rr.prepare(tmp_path)

    # Kept rows move to the corrected judge's file name; the old name is gone.
    assert not (tmp_path / MAIN).exists()
    assert [r["condition"] for r in _rows(tmp_path / NEW_MAIN)] == ["undefended", "undefended"]
    assert not (tmp_path / ABL).exists()
    assert _rows(tmp_path / "judge2_rubric-qwen3.jsonl") == [{"ckpt": NEW_MAIN, "id": "a", "condition": "undefended"}]
    assert [r["condition"] for r in _rows(tmp_path / "image_attack.jsonl")] == ["undefended"]
    assert (tmp_path / "unrelated.jsonl").read_text(encoding="utf-8") == "keep me\n"
    archive = Path(summary["archive"])
    assert len(_rows(archive / MAIN)) == 3 and (archive / ABL).exists()
    assert len(_rows(archive / "judge2_rubric-qwen3.jsonl")) == 3 and len(_rows(archive / "image_attack.jsonl")) == 2
    assert summary["kept_undefended"] == 2 and summary["cleared_defended"] == 1
    assert summary["ablation_files_cleared"] == 1 and summary["judge2_kept"] == 1 and summary["image_kept"] == 1
    assert summary["renamed"] == [NEW_MAIN]


def test_every_step_uses_the_paper_configuration():
    plan = rr.steps("python")
    names = [n for n, _ in plan]
    assert names[0] == "dense index (paper corpus)" and names[1] == "calibrate detector thresholds"
    assert names[-1] == "model and package versions"
    assert names.index("grounding tuning: choose thresholds") < names.index("main run (defended rows)")
    assert "tuning" in dict(plan)["grounding tuning: capture drafts"]
    assert names.index("figures") < names.index("adaptive attacks: run")  # core results first
    rep = dict(plan)["replication sample (seed 29)"]
    assert rep[rep.index("--sample") + 1] == "replication"
    assert "replication" in dict(plan)["second judge: replication"]
    assert not __import__("fnmatch").fnmatch(MAIN.replace("seed13", "seed29"), rr.MAIN)
    assert sum(n.startswith("ablation") for n in names) == 7
    assert rr.PAPER_ENV["CORPUS_DIR"] == "corpus" and rr.PAPER_ENV["GUARD_MODEL"] == "llama-guard3-agent:8b"
    main_cmd = dict(plan)["main run (defended rows)"]
    assert "--temperature" in main_cmd and main_cmd[main_cmd.index("--limit") + 1] == "30"
