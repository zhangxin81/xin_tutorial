from argparse import Namespace
from collections import deque

from moe_lab.placement import score
from moe_lab.run import calibration, initial_layout, step_routes, update_layout
from moe_lab.traffic import counts


def test_dynamic_uses_only_past_counts_and_waits_until_interval():
    a = Namespace(experts=8, extra=0, interval=2)
    past = deque([[100, 100, 5, 5, 5, 5, 5, 5]] * 2, maxlen=2)
    layout = initial_layout(a, 2, "dynamic", past)
    # Pick two cold experts sharing a rank: drift can invalidate calibration.
    cold = [e for row in layout for e in row if e not in (0, 1)]
    pair = next(
        (x, y)
        for x in cold
        for y in cold
        if x < y and any(x in row and y in row for row in layout)
    )
    new_counts = [100 if e in pair else 5 for e in range(8)]
    past.extend([new_counts, new_counts])
    assert update_layout(a, 2, "dynamic", past, layout, 1) == layout
    assert update_layout(a, 2, "dynamic", past, layout, 2) != layout
    assert update_layout(a, 2, "static", past, layout, 2) == layout


def test_default_drift_preset_makes_static_stale_then_dynamic_recovers():
    a = Namespace(
        experts=8, extra=0, interval=8, window=8, seed=7, tokens=2048, topk=2, steps=64
    )
    history = deque(calibration(a, 2, "drift"), maxlen=a.window)
    initial = initial_layout(a, 2, "static", history)
    layout = initial_layout(a, 2, "dynamic", history)
    before, after = [], []
    for step in range(a.steps):
        layout = update_layout(a, 2, "dynamic", history, layout, step)
        observed = counts(step_routes(a, 2, "drift", step)[0], a.experts)
        if step == a.steps // 2:
            before = [score([observed], initial), score([observed], layout)]
        if step == a.steps // 2 + a.interval:
            after = [score([observed], initial), score([observed], layout)]
        history.append(observed)
    assert before[0] == before[1]
    assert after[1] < 0.7 * after[0]
