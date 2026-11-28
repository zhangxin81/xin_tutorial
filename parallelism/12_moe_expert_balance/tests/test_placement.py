import pytest

from moe_lab.placement import linear, physical_routes, rebalance, score, validate


def test_hot_pair_is_split_without_changing_slot_budget():
    history = [[100, 100, 5, 5, 5, 5, 5, 5]]
    base = linear(8, 2)
    static = rebalance(history, 2, step_aware=False)
    validate(static, 8)
    assert [len(row) for row in static] == [4, 4]
    assert score(history, static) < score(history, base)


def test_per_step_load_distinguishes_equal_cumulative_totals():
    history = [[100, 100, 0, 0], [0, 0, 100, 100]]
    layout = rebalance(history, 2)
    assert score(history, layout) == 200
    assert score(history, [[0, 1], [2, 3]]) == 400


def test_replicas_preserve_logical_ids_and_split_each_sources_occurrences():
    history = [[600, 100, 100, 100]]
    layout = rebalance(history, 2, extra=2)
    validate(layout, 4)
    assert sum(row.count(0) for row in layout) >= 2
    ids = [[0, 1]] * 19
    physical = physical_routes(ids, layout, 0)
    flat = [e for row in layout for e in row]
    assert [[flat[p] for p in row] for row in physical] == ids
    copies = [p for p, e in enumerate(flat) if e == 0]
    loads = [sum(row[0] == p for row in physical) for p in copies]
    assert max(loads) - min(loads) <= 1


def test_preserving_slots_keeps_equivalent_layout_unchanged():
    previous = [[2, 0], [3, 1]]
    assert rebalance([[100, 100, 5, 5]], 2, previous=previous) == previous


@pytest.mark.parametrize("layout", [[[0, 1], [2]], [[0, 1], [1, 2]], [[0, 1], [2, 9]]])
def test_invalid_layout_is_rejected(layout):
    with pytest.raises(ValueError):
        validate(layout, 4)


def test_invalid_slot_budget_is_rejected():
    with pytest.raises(ValueError):
        linear(8, 3)
