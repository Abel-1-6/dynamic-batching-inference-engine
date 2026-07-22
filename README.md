# Dynamic Batching Inference Engine

A Python inference service that batches concurrent requests together
before running them through a model, instead of processing each request
one at a time. Built to understand the core scheduling tradeoff that
production LLM-serving systems like vLLM and NVIDIA Dynamo are built
around: batch too eagerly and you waste compute on tiny batches; wait
too long and you add latency for the first request in the batch.

## How it works

Requests (HTTP or CLI) are dropped onto an `asyncio.Queue` paired with a
`Future`. A single background worker task pulls from the queue and forms
a batch using two triggers, whichever fires first:

1. the batch hits `MAX_BATCH_SIZE` (default 8), or
2. `MAX_WAIT_MS` (default 50ms) has elapsed since the first item in the
   forming batch arrived

The batch is tokenized together and run through a DistilBERT sentiment
model in a **single forward pass**, then results are routed back to each
caller. This part matters: it's real batched tensor computation, not a
loop that calls itself "batching."

```
Requests -> asyncio.Queue -> [batch trigger: size OR timeout] -> single
forward pass -> results routed back to each caller's Future
```

## Project structure

```
app/
├── main.py      FastAPI HTTP interface (POST /infer, GET /stats)
├── engine.py    The batching queue + scheduler (the core of the project)
├── model.py     DistilBERT sentiment model wrapper, true batch inference
└── config.py    MAX_BATCH_SIZE / MAX_WAIT_MS knobs
cli.py           CLI client — send one text, or many concurrently via --file
benchmark.py     Proves batching is actually faster than sequential
```

## Running it

```bash
pip install -r requirements.txt

# Terminal 1: start the server
uvicorn app.main:app --reload

# Terminal 2: single request
python cli.py "This is amazing!"

# Terminal 2: many concurrent requests (this is what actually batches)
python cli.py --file sample_texts.txt

# Check batching stats
curl http://localhost:8000/stats
```

## Benchmark

```bash
python benchmark.py
```

This runs the same 64 texts through the same model twice — once one at a
time, once in batches — and prints real throughput numbers for your
hardware. Don't reuse numbers from someone else's run; regenerate your
own before putting a speedup figure on a resume or README.

## Design notes / tradeoffs worth discussing in an interview

- **MAX_WAIT_MS is a latency/throughput dial.** Lower it for
  latency-sensitive traffic, raise it for throughput-heavy batch
  workloads. This is the same knob vLLM's continuous batching and
  Dynamo's scheduler expose in more sophisticated forms.
- **The worker loop is single-threaded by design** — only one batch is
  "in flight" through the model at a time, which keeps this simple and
  correct on CPU. A GPU-backed version would want overlapping batches
  (start tokenizing/queuing the next batch while the current one runs
  inference), which is one honest limitation to name if asked "how would
  you scale this further."
- **Model inference runs in a thread pool executor**, not directly on
  the event loop, so slow inference doesn't block new requests from
  being queued for the next batch.
