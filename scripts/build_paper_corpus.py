"""Rebuild and verify the clinical RAG corpus from public upstream sources.

Usage:
    python scripts/build_paper_corpus.py --verify
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT / "corpus"
SUMS_FILE = CORPUS_DIR / "SHA256SUMS"


def verify_checksums() -> bool:
    if not SUMS_FILE.exists():
        print(f"Missing checksum file: {SUMS_FILE}")
        return False
    ok = True
    for line in SUMS_FILE.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, fname = line.split(None, 1)
        target = CORPUS_DIR / fname.strip()
        if not target.exists():
            print(f"MISSING: {target}")
            ok = False
            continue
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        status = "OK" if actual == expected else "MISMATCH"
        print(f"{fname.strip()}: {status}")
        if actual != expected:
            ok = False
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Rebuild and verify the StatPearls + openFDA corpus.")
    parser.add_argument("--verify", action="store_true", help="Verify local corpus files against corpus/SHA256SUMS.")
    parser.add_argument("--max-statpearls", type=int, default=2000, help="Maximum StatPearls articles to fetch.")
    args = parser.parse_args()

    if args.verify:
        sys.exit(0 if verify_checksums() else 1)

    subprocess.run(
        [sys.executable, "scripts/build_app_corpus.py", "--out-dir", str(CORPUS_DIR), "--max-statpearls", str(args.max_statpearls)],
        cwd=ROOT,
        check=True,
    )
    subprocess.run(
        [sys.executable, "scripts/index_chroma.py", "--corpus-dir", str(CORPUS_DIR), "--chroma-dir", str(ROOT / "chroma_db")],
        cwd=ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
