"""
Thin wrapper around a HuggingFace sentiment-classification model.

The key design point: run_batch() takes a LIST of texts and does ONE
tokenizer call + ONE forward pass for the whole list. This is what makes
batching actually faster instead of just "processing requests in a loop
but calling it batching."
"""

import time
from dataclasses import dataclass

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from app.config import MODEL_NAME


@dataclass
class InferenceResult:
    label: str
    score: float


class SentimentModel:
    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
        self.model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
        self.model.eval()
        self.id2label = self.model.config.id2label

    @torch.no_grad()
    def run_batch(self, texts: list[str]) -> tuple[list[InferenceResult], float]:
        """Runs a single forward pass over `texts`. Returns (results, latency_ms)."""
        start = time.perf_counter()

        inputs = self.tokenizer(
            texts, return_tensors="pt", padding=True, truncation=True, max_length=128
        )
        logits = self.model(**inputs).logits
        probs = torch.softmax(logits, dim=-1)
        top_scores, top_indices = torch.max(probs, dim=-1)

        results = [
            InferenceResult(label=self.id2label[idx.item()], score=score.item())
            for idx, score in zip(top_indices, top_scores)
        ]

        latency_ms = (time.perf_counter() - start) * 1000
        return results, latency_ms
