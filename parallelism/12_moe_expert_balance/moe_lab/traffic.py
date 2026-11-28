"""Reproducible synthetic gate logits: controlled hot pairs, not model traces."""

import math
import random


def routes(seed, step, tokens, experts=8, topk=2, scenario="stationary"):
    rng = random.Random(seed * 1000003 + step)
    hot = (0, 1)
    if scenario == "drift" and step >= 0:
        hot = (experts // 2 - 1, experts - 2)
    if scenario == "single-hot":
        hot = (0,)
    bias = 0.0 if scenario == "uniform" else 2.0
    ids, weights = [], []
    for _ in range(tokens):
        logits = [rng.gauss(0, 1) + (bias if e in hot else 0) for e in range(experts)]
        selected = sorted(range(experts), key=lambda e: -logits[e])[:topk]
        exps = [math.exp(logits[e] - logits[selected[0]]) for e in selected]
        total = sum(exps)
        ids.append(selected)
        weights.append([v / total for v in exps])
    return ids, weights


def counts(ids, experts):
    result = [0] * experts
    for row in ids:
        for e in row:
            result[e] += 1
    return result
