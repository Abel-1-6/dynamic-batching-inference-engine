"""
The core of the project: an async request queue plus a dynamic batching
scheduler.

Requests arrive one at a time (from FastAPI or the CLI) and are dropped
onto an asyncio.Queue paired with a Future. A single background worker
task pulls items off the queue and forms a batch using two triggers,
whichever fires first:

  1. the batch reaches MAX_BATCH_SIZE, or
  2. MAX_WAIT_MS has elapsed since the first item in the forming batch
     arrived.

The batch is then handed to the (CPU-bound, blocking) model in a thread
pool executor so it doesn't block the asyncio event loop while other
requests keep arriving for the *next* batch.
"""

import asyncio
import time
from dataclasses import dataclass, field

from app.config import MAX_BATCH_SIZE, MAX_WAIT_MS
from app.model import InferenceResult, SentimentModel


@dataclass
class EngineStats:
    total_requests: int = 0
    total_batches: int = 0
    batch_sizes: list[int] = field(default_factory=list)

    @property
    def avg_batch_size(self) -> float:
        return sum(self.batch_sizes) / len(self.batch_sizes) if self.batch_sizes else 0.0


class BatchingEngine:
    def __init__(self, model: SentimentModel):
        self.model = model
        self.queue: asyncio.Queue[tuple[str, asyncio.Future]] = asyncio.Queue()
        self.stats = EngineStats()
        self._worker_task: asyncio.Task | None = None

    def start(self):
        self._worker_task = asyncio.create_task(self._worker_loop())

    async def stop(self):
        if self._worker_task:
            self._worker_task.cancel()

    async def submit(self, text: str) -> InferenceResult:
        """Called by request handlers. Blocks (async) until this text's
        result is ready, without blocking anyone else's requests."""
        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        self.stats.total_requests += 1
        await self.queue.put((text, future))
        return await future

    async def _worker_loop(self):
        loop = asyncio.get_running_loop()

        while True:
            batch_texts: list[str] = []
            batch_futures: list[asyncio.Future] = []

            # Block until at least one request arrives.
            text, fut = await self.queue.get()
            batch_texts.append(text)
            batch_futures.append(fut)

            deadline = time.monotonic() + (MAX_WAIT_MS / 1000)

            # Keep pulling more requests until the batch is full or time runs out.
            while len(batch_texts) < MAX_BATCH_SIZE:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    text, fut = await asyncio.wait_for(self.queue.get(), timeout=remaining)
                    batch_texts.append(text)
                    batch_futures.append(fut)
                except asyncio.TimeoutError:
                    break

            self.stats.total_batches += 1
            self.stats.batch_sizes.append(len(batch_texts))

            # Run the actual model inference off the event loop thread.
            results, latency_ms = await loop.run_in_executor(
                None, self.model.run_batch, batch_texts
            )

            for future, result in zip(batch_futures, results):
                if not future.done():
                    future.set_result(result)
