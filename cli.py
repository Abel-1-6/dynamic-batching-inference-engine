"""
CLI client for the Dynamic Batching Inference Engine.

Two modes:
  - single text: `python cli.py "I love this"` sends one request.
  - --file: sends many texts concurrently, which is what actually
    triggers batching (a single sequential CLI call obviously can't
    batch with itself).

Run the server first: `uvicorn app.main:app --reload`
"""

import argparse
import asyncio
import time

import httpx

SERVER_URL = "http://localhost:8000"


async def send_one(client: httpx.AsyncClient, text: str):
    resp = await client.post(f"{SERVER_URL}/infer", json={"text": text})
    resp.raise_for_status()
    return text, resp.json()


async def send_many(texts: list[str]):
    async with httpx.AsyncClient(timeout=30) as client:
        start = time.perf_counter()
        # Fire all requests concurrently so the server's engine can batch them.
        results = await asyncio.gather(*(send_one(client, t) for t in texts))
        elapsed = time.perf_counter() - start

    for text, result in results:
        print(f"{result['label']:8s} ({result['score']:.3f})  {text[:60]}")

    print(f"\n{len(texts)} requests completed in {elapsed:.3f}s "
          f"({len(texts) / elapsed:.1f} req/s)")

    stats_resp = httpx.get(f"{SERVER_URL}/stats")
    print("Engine stats:", stats_resp.json())


def main():
    parser = argparse.ArgumentParser(description="Client for the batching inference engine")
    parser.add_argument("text", nargs="?", help="Single text to classify")
    parser.add_argument("--file", help="Path to a file with one text per line, sent concurrently")
    args = parser.parse_args()

    if args.file:
        with open(args.file) as f:
            texts = [line.strip() for line in f if line.strip()]
        asyncio.run(send_many(texts))
    elif args.text:
        asyncio.run(send_many([args.text]))
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
