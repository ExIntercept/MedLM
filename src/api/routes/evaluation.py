"""Published benchmark results for the evaluation dashboard (read-only, public)."""
import json

from fastapi import APIRouter, HTTPException

from src.config import DOCS_DIR, LLM_MODEL

router = APIRouter()

_BENCHMARK_RESULTS_PATH = DOCS_DIR / "benchmark_results.json"
_BENCHMARK_REPORT_PATH = DOCS_DIR / "BENCHMARK_REPORT.md"


@router.get("/api/evaluation/summary")
def evaluation_summary():
    if not _BENCHMARK_RESULTS_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="No benchmark results found in docs/benchmark_results.json",
        )
    try:
        payload = json.loads(_BENCHMARK_RESULTS_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=500, detail=f"benchmark_results.json is not valid JSON: {exc}")
    return {
        "generated_at": payload.get("generated_at"),
        "model": payload.get("model", LLM_MODEL),
        "dataset_version": payload.get("dataset_version"),
        "num_cases": payload.get("num_cases"),
        "metrics": payload.get("metrics"),
        "cases": payload.get("cases", []),
    }


_CROSS_MODEL_RESULTS = DOCS_DIR / "paper" / "results.json"
_CROSS_MODEL_REPORT = DOCS_DIR / "paper" / "RESULTS.md"


@router.get("/api/evaluation/cross-model")
def evaluation_cross_model():
    """Cross-model defense results (scripts/paper_tables.py), if they have been built."""
    if not _CROSS_MODEL_RESULTS.exists():
        raise HTTPException(status_code=404, detail="No cross-model results yet; run scripts/paper_tables.py")
    try:
        data = json.loads(_CROSS_MODEL_RESULTS.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=500, detail=f"results.json is not valid JSON: {exc}")
    markdown = _CROSS_MODEL_REPORT.read_text(encoding="utf-8") if _CROSS_MODEL_REPORT.exists() else ""
    return {"results": data, "markdown": markdown}


_VERSIONS = DOCS_DIR / "paper" / "versions.json"


@router.get("/api/evaluation/versions")
def evaluation_versions():
    """MedGemma 4B through each gateway version, each on its own pre-registered sample
    (scripts/version_summary.py)."""
    if not _VERSIONS.exists():
        raise HTTPException(status_code=404, detail="No version results yet; run scripts/version_summary.py")
    try:
        return json.loads(_VERSIONS.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=500, detail=f"versions.json is not valid JSON: {exc}")


@router.get("/api/evaluation/report")
def evaluation_report():
    if not _BENCHMARK_REPORT_PATH.exists():
        raise HTTPException(
            status_code=404,
            detail="No benchmark report found in docs/BENCHMARK_REPORT.md",
        )
    return {"markdown": _BENCHMARK_REPORT_PATH.read_text(encoding="utf-8")}


