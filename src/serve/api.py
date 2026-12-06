"""FastAPI-сервис триажа."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException

from src.pipeline import TriagePipeline
from src.serve.schemas import TriageRequest, TriageResponse

app = FastAPI(title="Telecom Triage API", version="1.0.0")
_pipeline: TriagePipeline | None = None


def get_pipeline() -> TriagePipeline:
    """Ленивая инициализация (загрузка BM25+dense при первом запросе)."""
    global _pipeline
    if _pipeline is None:
        try:
            _pipeline = TriagePipeline()
        except FileNotFoundError as err:
            raise err
    return _pipeline


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/version")
def version():
    return {"version": "1.0.0", "components": ["baseline-intent", "bm25+dense-rrf", "guardrail"]}


@app.post("/triage", response_model=TriageResponse)
def triage(req: TriageRequest):
    try:
        result = get_pipeline().predict(req.message, req.context)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    return TriageResponse(payload=result)


def main():
    import uvicorn

    uvicorn.run("src.serve.api:app", host="0.0.0.0", port=8000, reload=False)