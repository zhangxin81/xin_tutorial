from types import SimpleNamespace

import numpy as np

from moe_lab.wide import move_plan, placements, split_plan, traffic


def test_rank_splits_match_logical_counts_with_a_reordered_layout():
    a = SimpleNamespace(
        seed=17,
        layers=4,
        ranks=4,
        experts=16,
        tokens=31,
        window=4,
        steps=8,
        topk=3,
        trace_data=None,
    )
    history = np.stack([traffic(a, i)[2] for i in range(-4, 0)])
    layouts = placements(history, a, "static")
    ids, w, counts = traffic(a, 5)
    np.testing.assert_allclose(w.sum(-1), 1, atol=1e-6)
    assert np.all(np.diff(np.sort(ids, axis=-1), axis=-1) != 0)
    for i, layout in enumerate(layouts):
        _, _, mat = split_plan(ids[i], layout, a.ranks)
        assert mat.sum() == a.ranks * a.tokens * a.topk
        np.testing.assert_array_equal(mat.sum(0), counts[i][layout].sum(1))


def test_move_plan_preserves_expert_identity_and_matches_peers():
    old = [[0, 1], [2, 3], [4, 5], [6, 7]]
    new = [[7, 6], [2, 1], [5, 4], [0, 3]]
    plan = [move_plan(old, new, r) for r in range(4)]
    for r, (send, recv, local, moved) in enumerate(plan):
        assert moved == 5
        assert all(old[r][i] == new[r][j] for i, j in local)
        for s, sources in enumerate(send):
            assert [old[r][i] for i in sources] == [new[s][j] for j in plan[s][1][r]]
        assert len(local) + sum(map(len, recv)) == 2
