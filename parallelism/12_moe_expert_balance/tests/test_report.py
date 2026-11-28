from moe_lab.report import summarize


def test_throughput_counts_input_tokens_once_and_includes_migration_step():
    env = {"ranks": 2, "args": {"tokens": 10, "topk": 2}}
    steps = [
        dict(
            scenario="stationary",
            policy="dynamic",
            repeat=0,
            step=i,
            phase="A",
            step_ms=ms,
            lb=1,
            expert_ms=1,
            changed=i == 1,
            migration_ms=8 if i == 1 else 0,
            migration_bytes=100 if i == 1 else 0,
            peak_allocated_bytes=1000,
        )
        for i, ms in enumerate([2, 10])
    ]
    result = summarize(env, steps)[0]
    assert result["throughput_median"] == 40 * 1000 / 12
    assert result["step_max_ms"] == 10
    assert result["step_p95_ms"] == 9.6
    assert result["migrations"] == 1
