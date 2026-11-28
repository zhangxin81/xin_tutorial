"""Count-based expert placement; no PyTorch or GPU needed."""

from collections import Counter


def validate(layout, experts):
    if not layout or not layout[0] or len({len(row) for row in layout}) != 1:
        raise ValueError("Each rank must have the same nonzero slot capacity")
    if set(e for row in layout for e in row) != set(range(experts)):
        raise ValueError("Layout must cover every logical expert, with valid IDs")


def linear(experts, ranks, extra=0):
    if ranks < 1 or experts < 1 or extra < 0 or (experts + extra) % ranks:
        raise ValueError("Total physical slots must be divisible by rank count")
    ids = list(range(experts)) + [i % experts for i in range(extra)]
    capacity = len(ids) // ranks
    return [ids[r * capacity : (r + 1) * capacity] for r in range(ranks)]


def score(history, layout):
    """Sum of per-step maximum rank counts (fractional replica estimate)."""
    copies = Counter(e for row in layout for e in row)
    return sum(
        max(sum(step[e] / copies[e] for e in row) for row in layout) for step in history
    )


def rebalance(history, ranks, extra=0, step_aware=True, previous=None):
    """Place hot experts first; optionally add replicas before placement.

    Static uses cumulative load. Dynamic preserves each step's load vector.
    Both have equal slot capacity, and neither inspects future traffic.
    """
    if not history or not history[0]:
        raise ValueError("A nonempty calibration/history window is required")
    experts = len(history[0])
    linear(experts, ranks, extra)
    if any(len(s) != experts or any(n < 0 for n in s) for s in history):
        raise ValueError("History must have equal-length nonnegative count rows")
    copies = [1] * experts
    for _ in range(extra):

        def replica_score(candidate):
            return sum(
                max(s[e] / (copies[e] + (e == candidate)) for e in range(experts))
                for s in history
            )

        copies[min(range(experts), key=replica_score)] += 1
    vectors = (
        history
        if step_aware
        else [[sum(s[e] for s in history) for e in range(experts)]]
    )
    order = sorted(
        (e for e in range(experts) for _ in range(copies[e])),
        key=lambda e: (-sum(s[e] for s in history) / copies[e], e),
    )
    capacity = len(order) // ranks
    layout = [[] for _ in range(ranks)]
    loads = [[0.0] * len(vectors) for _ in range(ranks)]
    for e in order:

        def placement_score(r):
            return sum(
                max(
                    loads[q][i] + (s[e] / copies[e] if q == r else 0)
                    for q in range(ranks)
                )
                for i, s in enumerate(vectors)
            )

        r = min(
            (r for r in range(ranks) if len(layout[r]) < capacity), key=placement_score
        )
        layout[r].append(e)
        loads[r] = [v + s[e] / copies[e] for v, s in zip(loads[r], vectors)]
    if previous is not None:
        # Experts staying on a rank keep their slots, reducing needless copies.
        for r, row in enumerate(layout):
            remaining = row.copy()
            kept = [None] * capacity
            for slot, e in enumerate(previous[r]):
                if e in remaining:
                    kept[slot] = e
                    remaining.remove(e)
            layout[r] = [remaining.pop(0) if e is None else e for e in kept]
    validate(layout, experts)
    return layout


def physical_routes(ids, layout, source_rank):
    """Round-robin occurrences of each logical expert across its copies."""
    slots = {}
    capacity = len(layout[0])
    for r, row in enumerate(layout):
        for slot, e in enumerate(row):
            slots.setdefault(e, []).append(r * capacity + slot)
    cursor = Counter()
    result = []
    for row in ids:
        routed = []
        for e in row:
            choices = slots[e]
            routed.append(choices[(source_rank + cursor[e]) % len(choices)])
            cursor[e] += 1
        result.append(routed)
    return result
