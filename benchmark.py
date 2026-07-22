"""
Benchmark: proves the batching engine gives a real throughput improvement
over naive one-request-at-a-time inference, using the SAME model and
SAME hardware for a fair comparison.

This does NOT hit the FastAPI server — it runs the model directly, once
sequentially (one text per forward pass) and once in full batches, so the
numbers reflect the model/batching layer itself rather than network or
HTTP overhead.

Run: python benchmark.py
"""

import time

from app.config import MAX_BATCH_SIZE
from app.model import SentimentModel

SAMPLE_TEXTS = [
    "I absolutely loved this movie, best one this year.",
    "Terrible service, I will never come back here.",
    "It was okay, nothing special but not bad either.",
    "This product changed my life, highly recommend!",
    "Waste of money, broke after two days.",
    "Pretty good value for the price honestly.",
    "I'm disappointed, expected way more from this.",
    "Absolutely fantastic experience from start to finish.",
] * 8  # 64 requests total


def benchmark_sequential(model: SentimentModel, texts: list[str]) -> float:
    start = time.perf_counter()
    for text in texts:
        model.run_batch([text])  # batch of 1 == naive sequential processing
    return time.perf_counter() - start


def benchmark_batched(model: SentimentModel, texts: list[str], batch_size: int) -> float:
    start = time.perf_counter()
    for i in range(0, len(texts), batch_size):
        chunk = texts[i:i + batch_size]
        model.run_batch(chunk)
    return time.perf_counter() - start


def main():
    print(f"Loading model... (this happens once, not timed)")
    model = SentimentModel()

    print(f"\nBenchmarking on {len(SAMPLE_TEXTS)} requests, batch_size={MAX_BATCH_SIZE}\n")

    seq_time = benchmark_sequential(model, SAMPLE_TEXTS)
    seq_throughput = len(SAMPLE_TEXTS) / seq_time
    print(f"Sequential (batch=1):   {seq_time:.3f}s total  |  {seq_throughput:.1f} req/s")

    batch_time = benchmark_batched(model, SAMPLE_TEXTS, MAX_BATCH_SIZE)
    batch_throughput = len(SAMPLE_TEXTS) / batch_time
    print(f"Batched (batch={MAX_BATCH_SIZE}):       {batch_time:.3f}s total  |  {batch_throughput:.1f} req/s")

    speedup = seq_time / batch_time
    print(f"\nSpeedup from batching: {speedup:.2f}x")
    print("(Paste this output into your README as your real numbers —")
    print(" they'll vary by CPU/GPU, so don't reuse someone else's figures.)")


if __name__ == "__main__":
    main()
