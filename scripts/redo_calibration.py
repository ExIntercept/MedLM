"""Redo the detector calibration inside a paper rerun that already moved on.

Stop the rerun first (Ctrl+C). This marks the calibration step as not done,
and removes the defended rows the main run wrote with the old thresholds
(kept in a backup next to each file); undefended rows are untouched. Then
start scripts/rerun_paper_experiments.py again.
"""
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import rerun_paper_experiments as rr  # noqa: E402

STEP = "calibrate detector thresholds"


def main() -> int:
    state = json.loads(rr.STATE.read_text(encoding="utf-8"))
    later = [n for n in state["done"] if n.startswith(("main run", "ablation"))]
    if later:
        print(f"Finished steps used the old thresholds too: {later}. Remove them from {rr.STATE} by hand.")
        return 1
    if STEP in state["done"]:
        state["done"].remove(STEP)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    for path in sorted(rr.RUNS.glob(rr.MAIN)):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        keep = [r for r in rows if r.get("condition") == "undefended"]
        if len(keep) != len(rows):
            shutil.copy2(path, path.with_suffix(f".before_recalibration_{stamp}.bak"))
            path.write_text("".join(json.dumps(r) + "\n" for r in keep), encoding="utf-8")
            print(f"removed {len(rows) - len(keep)} defended rows from {path.name}")
    rr.STATE.write_text(json.dumps(state, indent=2), encoding="utf-8")
    rr.log("redo_calibration: calibration step reset; defended main-run rows written with the old thresholds removed")
    print("Done. Start the rerun again.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
