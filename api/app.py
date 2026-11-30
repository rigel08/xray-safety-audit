"""A small service that returns a prediction together with the reasons not to trust it.

    python -m src.bundle
    uvicorn api.app:app --port 8000        # then open http://localhost:8000/docs

Research demo. Not a medical device; never use it on real patient decisions.
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile

from src.auditor import BUNDLE, DISCLAIMER, Auditor, preprocess

MAX_UPLOAD_BYTES = 20 * 1024 * 1024

state = {}


@asynccontextmanager
async def lifespan(_: FastAPI):
    if not BUNDLE.exists():
        raise RuntimeError(f"{BUNDLE} is missing. Run: python -m src.bundle")
    state["auditor"] = Auditor()
    yield
    state.clear()


app = FastAPI(title="X-ray safety audit demo", description=DISCLAIMER, lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "members": len(state["auditor"].models)}


@app.post("/predict")
def predict_endpoint(file: UploadFile = File(...)):
    raw = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "file is larger than 20 MB")
    auditor = state["auditor"]
    try:
        image = preprocess(raw, auditor.bundle["image_size"])
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    return auditor.assess(image)
