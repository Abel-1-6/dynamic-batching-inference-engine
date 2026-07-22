"""
FastAPI HTTP interface to the batching engine.

Each incoming request is submitted individually to the engine's queue —
the batching happens transparently underneath. From the caller's point
of view this looks like a normal single-request API; the engine decides
when/how to group requests into batches.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from pydantic import BaseModel

from app.engine import BatchingEngine
from app.model import SentimentModel

engine: BatchingEngine | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    model = SentimentModel()
    engine = BatchingEngine(model)
    engine.start()
    yield
    await engine.stop()


app = FastAPI(title="Dynamic Batching Inference Engine", lifespan=lifespan)


class InferenceRequest(BaseModel):
    text: str


class InferenceResponse(BaseModel):
    label: str
    score: float


class StatsResponse(BaseModel):
    total_requests: int
    total_batches: int
    avg_batch_size: float


@app.post("/infer", response_model=InferenceResponse)
async def infer(request: InferenceRequest):
    result = await engine.submit(request.text)
    return InferenceResponse(label=result.label, score=result.score)


@app.get("/stats", response_model=StatsResponse)
async def stats():
    s = engine.stats
    return StatsResponse(
        total_requests=s.total_requests,
        total_batches=s.total_batches,
        avg_batch_size=round(s.avg_batch_size, 2),
    )


@app.get("/health")
async def health():
    return {"status": "ok"}
