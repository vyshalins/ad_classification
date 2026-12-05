"""HTTP API for the CN / MCI / AD demonstration. Intended for localhost only."""

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .inference import ROOT, Classifier, InvalidInput
from .uploads import MAX_BYTES, Uploads

RESULTS = ROOT / "results" / "improved"
SITE = Path(__file__).resolve().parents[1] / "frontend" / "dist"


@asynccontextmanager
async def lifespan(app):
    app.state.classifier = Classifier()
    app.state.uploads = Uploads()
    yield


app = FastAPI(title="CN / MCI / AD classifier", lifespan=lifespan)
# Refuses requests that reach this server under any other host name.
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"]
)


@app.middleware("http")
async def no_cache_html(request: Request, call_next):
    response = await call_next(request)
    if response.headers.get("content-type", "").startswith("text/html"):
        response.headers["Cache-Control"] = "no-store"
    return response


class PredictRequest(BaseModel):
    tier: Literal["inclusive", "cognitive", "restricted"] = "inclusive"
    case_id: int | None = None
    image_id: str | None = None  # from /api/images; kept for single-image callers
    image_ids: list[str] | None = None  # from /api/images; not used together with a case
    genotype: str | None = None
    inputs: dict[str, float | None]


@app.exception_handler(InvalidInput)
async def invalid_input(request: Request, error: InvalidInput):
    return JSONResponse({"detail": str(error), "errors": error.errors}, status_code=422)


@app.exception_handler(KeyError)
async def not_found(request: Request, error: KeyError):
    return JSONResponse({"detail": "Not found"}, status_code=404)


@app.get("/api/schema")
def schema(request: Request):
    return request.app.state.classifier.schema()


@app.get("/api/cases")
def cases(request: Request):
    return request.app.state.classifier.cases()


@app.get("/api/typical")
def typical(request: Request):
    return request.app.state.classifier.typical


@app.get("/api/cases/{case_id}")
def case(case_id: int, request: Request):
    return request.app.state.classifier.case(case_id)


@app.get("/api/cases/{case_id}/diagnosis")
def diagnosis(case_id: int, request: Request):
    """Separate from the case, so the answer is only sent when asked for."""
    return {"diagnosis": request.app.state.classifier.diagnosis(case_id)}


@app.post("/api/images")
async def add_image(request: Request):
    """The file itself is the request body."""
    data = bytearray()
    async for chunk in request.stream():
        data += chunk
        if len(data) > MAX_BYTES:
            raise InvalidInput({"image": f"This file is larger than {MAX_BYTES // 10**6} MB."})
    return await run_in_threadpool(request.app.state.uploads.add, bytes(data))


@app.post("/api/predict")
def predict(body: PredictRequest, request: Request):
    image = None
    ids = body.image_ids if body.image_ids is not None else (
        [body.image_id] if body.image_id is not None else []
    )
    if ids:
        if body.case_id is not None:
            raise InvalidInput({"image": "A stored case already has its own MRI."})
        image = request.app.state.uploads.combine(ids)
    return request.app.state.classifier.predict(
        body.tier, body.inputs, body.genotype, body.case_id, image
    )


@app.get("/api/metrics")
def metrics():
    needed = ["test_results.csv", "confusion_matrices.json", "old_test_results.csv",
              "cv_results.csv", "leakage_checks.json", "selection.json",
              "image_results.json"]
    if any(not (RESULTS / name).exists() for name in needed):
        raise HTTPException(503, "Test results are not available yet.")

    def table(name):
        return pd.read_csv(RESULTS / name).to_dict("records")

    def document(name):
        return json.loads((RESULTS / name).read_text())

    # The old scores were saved to four decimals. Restore the exact fraction of
    # test participants so they round correctly (80 of 188 is 42.6%, not 42.5%).
    old = table("old_test_results.csv")
    people = sum(map(sum, document("confusion_matrices.json")["MRI"]))
    for row in old:
        row["accuracy"] = round(row["accuracy"] * people) / people

    selection = document("selection.json")
    cv = pd.read_csv(RESULTS / "cv_results.csv")
    ablation = {}
    for tier, choice in selection["tiers"].items():
        removed = cv[(cv["stage"] == "ablation") & (cv["subject"] == tier)]
        ablation[tier] = {
            "all": choice["cv_accuracy"],
            **dict(zip(removed["method"], removed["accuracy"])),
        }
    return {
        "test": table("test_results.csv"),
        "old": old,
        "confusion": document("confusion_matrices.json"),
        "ablation": ablation,
        "leakage": document("leakage_checks.json"),
        "images": document("image_results.json"),
    }


if SITE.exists():
    app.mount("/", StaticFiles(directory=SITE, html=True), name="site")
