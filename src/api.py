import json
import os
from contextlib import asynccontextmanager
import logging
import re
import threading

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from insights import generate_report, prep

log = logging.getLogger("api")
@asynccontextmanager
async def lifespan(_app):
    if os.getenv("WARMUP", "1") == "1":
        log.info("warming up (importing the ML stack)...")
        import pipeline  # noqa: F401
        import sentiment
        sentiment.warm()
        log.info("ready")
    yield


app = FastAPI(title="Brand sentiment API", lifespan=lifespan)
_lock = threading.Lock()


class BrandRequest(BaseModel):
    brand: str


def _dataset(brand):
    from pipeline import build_dataset  # heavy imports (torch) only when needed
    return build_dataset(brand)


def _load(brand):
    brand = re.sub(r"\s+", " ", brand).strip()
    if not 2 <= len(brand) <= 60:
        raise HTTPException(status_code=422, detail="brand must be 2-60 characters")
    if not _lock.acquire(timeout=60):
        raise HTTPException(status_code=503, detail="Server busy, try again shortly")
    try:
        return brand, prep(_dataset(brand))
    except Exception:
        log.exception("pipeline failed for %r", brand)
        raise HTTPException(status_code=502,
                            detail="Could not collect or classify comments (quota or network?)")
    finally:
        _lock.release()


def _records(df):
    return json.loads(df.to_json(orient="records"))


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze")
def analyze(req: BrandRequest):
    brand, df = _load(req.brand)
    kept = df[df["relevant"] & df["sentiment"].notna()]
    if kept.empty:
        raise HTTPException(status_code=404, detail="No on-topic English comments found")
    share = (kept["sentiment"].value_counts(normalize=True)
             .reindex(["positive", "neutral", "negative"]).fillna(0).mul(100).round(1))
    return {"brand": brand, "collected": int(len(df)), "on_topic": int(len(kept)),
            "share_pct": share.to_dict(),
            "note": "Small sample" if len(kept) < 100 else ""}


@app.post("/report")
def report(req: BrandRequest):
    brand, df = _load(req.brand)
    stats, qdf, text, notes = generate_report(brand, df)
    return {"brand": brand, "aspects": _records(stats), "evidence": _records(qdf),
            "report": text, "format_checks": notes}
