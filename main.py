"""Start the MedLM API (development server with auto-reload).

The medical model, Llama Guard and (optionally) the vision model are reached
over HTTP as configured in .env, normally a local Ollama. run.ps1 / run.sh do
the same with the checks a first run needs.
"""
import uvicorn

if __name__ == "__main__":
    print("=" * 65)
    print("MedLM: secure clinical assistant  ->  http://127.0.0.1:8600")
    print("=" * 65)
    uvicorn.run("src.api.server:app", host="127.0.0.1", port=8600, reload=True)
