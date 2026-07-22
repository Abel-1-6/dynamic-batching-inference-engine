"""
Tunable knobs for the batching scheduler.

MAX_BATCH_SIZE: hard cap on how many requests go into one forward pass.
MAX_WAIT_MS: how long the scheduler waits after the *first* item in a
             forming batch arrives before firing it anyway, even if
             the batch isn't full yet. This is the latency/throughput
             tradeoff knob — lower = more responsive, higher = better
             GPU/CPU utilization.
"""

MODEL_NAME = "distilbert-base-uncased-finetuned-sst-2-english"
MAX_BATCH_SIZE = 8
MAX_WAIT_MS = 50
