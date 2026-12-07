"""Write docs/paper/VERSIONS.md: exactly which models, packages and code the
paper's numbers came from.

An Ollama tag such as ``qwen3:8b`` can point to different weights over time;
the digest identifies them. Run this on the machine that produced the results,
right after the experiments (scripts/rerun_paper_experiments.py does).
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "paper" / "VERSIONS.md"
OLLAMA = "http://localhost:11434"
CONFIGS = ["cross_model_local.json", "judge_local_agent.json", "judge2_local.json"]
EXTRA_MODELS = ["llama-guard3-agent:8b", "llama-guard3-agent:1b"]
HF_MODELS = {
    "Prompt Guard (Layer A)": "PROMPT_GUARD_MODEL_ID",
    "Template matcher embeddings (Layer B)": "TEMPLATE_EMBED_MODEL_ID",
}
PACKAGES = ["torch", "transformers", "sentence-transformers", "fastapi", "rank-bm25", "chromadb",
            "sqlmodel", "numpy", "scikit-learn", "pandas"]


def wanted_models() -> list[str]:
    names = []
    for cfg in CONFIGS:
        path = ROOT / "scripts" / cfg
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        for m in data if isinstance(data, list) else [data]:
            names.append(m["model"])
    return list(dict.fromkeys(names + EXTRA_MODELS))


def ollama_tags(base: str = OLLAMA) -> dict[str, dict]:
    import requests

    try:
        r = requests.get(f"{base}/api/tags", timeout=10)
        r.raise_for_status()
    except Exception as exc:
        print(f"Ollama not reachable at {base}: {exc}", file=sys.stderr)
        return {}
    return {m["name"]: m for m in r.json().get("models", [])}


def _git(*args) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def _gpu() -> str:
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU only"
    except Exception:
        return "unknown"


def render(tags: dict[str, dict]) -> str:
    sys.path.insert(0, str(ROOT))
    from src import config

    lines = ["# Versions behind the reported results", "",
             f"Recorded {datetime.now(timezone.utc):%Y-%m-%d %H:%M UTC} by `scripts/record_versions.py`.", "",
             f"- Code: git commit `{_git('rev-parse', 'HEAD')}` (branch `{_git('rev-parse', '--abbrev-ref', 'HEAD')}`)",
             f"- Python {platform.python_version()} on {platform.system()} {platform.release()}; GPU: {_gpu()}",
             "", "## Ollama models", "", "| Model tag | Digest | Size (GB) | Pulled |", "|---|---|---|---|"]
    for name in wanted_models():
        m = tags.get(name) or tags.get(name + ":latest")
        if m is None:
            lines.append(f"| `{name}` | not installed | | |")
        else:
            lines.append(f"| `{name}` | `{m.get('digest', '')[:16]}` | {m.get('size', 0) / 1e9:.2f} | "
                         f"{str(m.get('modified_at', ''))[:10]} |")
    lines += ["", "## Hugging Face models", ""]
    for label, attr in HF_MODELS.items():
        lines.append(f"- {label}: `{getattr(config, attr, 'unknown')}`")
    lines += ["", "## Python packages", "", "| Package | Version |", "|---|---|"]
    for pkg in PACKAGES:
        try:
            v = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            v = "not installed"
        lines.append(f"| {pkg} | {v} |")
    lines += ["", "The full environment is pinned in `requirements-lock.txt`."]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    text = render(ollama_tags())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
