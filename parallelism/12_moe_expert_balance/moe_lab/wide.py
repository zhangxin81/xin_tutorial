"""EP4 replay of a model-shaped stack of routed BF16 expert layers."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from .placement import linear, rebalance, score

POLICIES = ("linear", "static", "dynamic")


def traffic(a, step):
    """Logical IDs, normalized weights, counts; negative steps are calibration."""
    if a.trace_data is not None:
        ids = a.trace_data[step + a.window]
        weights = np.full(ids.shape, 1 / a.topk, dtype=np.float32)
        return ids, weights, histogram(ids, a.experts)
    rng = np.random.default_rng([a.seed, step + a.window])
    layers = np.arange(a.layers)
    capacity = a.experts // a.ranks
    # Vary hotspot owners by layer. In phase B move the concentrated hot block.
    block = (layers * 3 + (step >= a.steps // 2)) % a.ranks
    noise = np.random.default_rng(a.seed + 1).normal(0, 0.65, (a.layers, a.experts))
    hot = np.arange(a.experts)[None, :] // capacity == block[:, None]
    if getattr(a, "skew", "stress") == "mild":
        # Spread the skew across layers instead of making every layer a worst case.
        strength = 0.05 + 0.53 * ((layers * 17) % 48) / 47
        noise += hot * strength[:, None]
    else:
        noise += hot * 1.65
    gumbel = rng.gumbel(size=(a.layers, a.ranks * a.tokens, a.experts)).astype(
        np.float32
    )
    gumbel += noise[:, None, :]
    ids = np.argpartition(gumbel, -a.topk, axis=-1)[..., -a.topk :].copy()
    logits = np.take_along_axis(gumbel, ids, axis=-1)
    exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return ids, exp / exp.sum(axis=-1, keepdims=True), histogram(ids, a.experts)


def histogram(ids, experts):
    return np.array([np.bincount(x.ravel(), minlength=experts) for x in ids])


def placements(history, a, policy, previous=None):
    if policy == "linear":
        return [linear(a.experts, a.ranks) for _ in range(a.layers)]
    result = []
    for layer, hist in enumerate(np.moveaxis(history, 1, 0).tolist()):
        prior = None if previous is None else previous[layer]
        new = rebalance(hist, a.ranks, step_aware=policy == "dynamic", previous=prior)
        if prior is not None and score(hist, new) >= 0.95 * score(hist, prior):
            new = prior
        result.append(new)
    return result


def split_plan(ids, layout, ranks, extra=0):
    capacity = len(layout[0])
    position = np.argsort(np.asarray(layout).reshape(-1))
    flat = ids.reshape(ranks, -1)
    if extra:
        copies = np.bincount(np.asarray(layout).reshape(-1))
        starts = copies.cumsum() - copies
        token = np.arange(ids.shape[-2] // ranks).repeat(ids.shape[-1])
        number = (np.arange(ranks)[:, None] + token[None, :]) % copies[flat]
        slots = position[starts[flat] + number]
    else:
        slots = position[flat]
    target = slots // capacity
    matrix = np.array([np.bincount(row, minlength=ranks) for row in target])
    return slots, target, matrix


def report_counts(data, layouts, a):
    ids, _, counts = data
    received, off_rank = [], 0
    for layer, layout in enumerate(layouts):
        _, _, matrix = split_plan(ids[layer], layout, a.ranks)
        received.append(matrix.sum(axis=0).tolist())
        off_rank += int(matrix.sum() - matrix.trace())
    return {
        "logical": counts.tolist(),
        "received": received,
        "off_rank": off_rank,
    }


def count(a, batches, calibration):
    results = {}
    for policy in POLICIES:
        history = list(calibration)
        layouts = placements(history, a, policy)
        rows = []
        for step, batch in enumerate(batches):
            changed = []
            if policy == "dynamic" and step and step % a.interval == 0:
                new = placements(history, a, policy, layouts)
                changed = [i for i, (x, y) in enumerate(zip(new, layouts)) if x != y]
                layouts = new
            rows.append(
                {
                    "step": step,
                    "changed": changed,
                    "layouts": layouts,
                    **report_counts(batch, layouts, a),
                }
            )
            history = (*history[1:], batch[2])
        results[policy] = rows
    a.output.write_text(json.dumps(results, separators=(",", ":")) + "\n")


def move_plan(old, new, rank):
    src = {e: (r, s) for r, row in enumerate(old) for s, e in enumerate(row)}
    dst = {e: (r, s) for r, row in enumerate(new) for s, e in enumerate(row)}
    ranks = len(old)
    send, recv = [[] for _ in old], [[] for _ in old]
    local = []
    moved = 0
    # Iterate by expert ID so sender and receiver order agree.
    for e in sorted(src):
        i, si = src[e]
        j, sj = dst[e]
        moved += i != j
        if i == j == rank:
            local.append((si, sj))
        elif i == rank:
            send[j].append(si)
        elif j == rank:
            recv[i].append(sj)
    assert len(local) + sum(map(len, recv)) == len(new[rank])
    assert len(send) == ranks
    return send, recv, local, moved


def migrate(weight, old, new, rank, torch, dist):
    if old == new:
        return weight, 0
    send, recv, local, moved = move_plan(old, new, rank)
    move_in = torch.empty(
        (sum(map(len, recv)), weight.shape[1]), device=weight.device, dtype=weight.dtype
    )
    if moved:
        source = torch.tensor(sum(send, []), device=weight.device, dtype=torch.long)
        dist.all_to_all_single(
            move_in,
            weight.index_select(0, source),
            list(map(len, recv)),
            list(map(len, send)),
        )
    result = torch.empty_like(weight)
    if local:
        si, sj = zip(*local)
        result[list(sj)] = weight[list(si)]
    if move_in.shape[0]:
        result[sum(recv, [])] = move_in
    return result, moved * weight.shape[1] * weight.element_size()


def grouped(x, w, offsets, hidden, mid, torch):
    cap = w.shape[0]
    gu = w[:, : 2 * hidden * mid].as_strided(
        (cap, hidden, 2 * mid), (w.shape[1], 2 * mid, 1)
    )
    down = w[:, 2 * hidden * mid :].as_strided(
        (cap, mid, hidden), (w.shape[1], hidden, 1)
    )
    g, u = torch._grouped_mm(x, gu, offs=offsets).chunk(2, dim=-1)
    return torch._grouped_mm(torch.nn.functional.silu(g) * u, down, offs=offsets)


def forward(x, w, ids, mix, layout, rank, a, torch, dist):
    slots, target, matrix = split_plan(ids, layout, a.ranks, getattr(a, "extra", 0))
    out_splits, in_splits = matrix[rank].tolist(), matrix[:, rank].tolist()
    order = torch.as_tensor(np.argsort(target[rank], kind="stable"), device=x.device)
    slot = torch.as_tensor(slots[rank] % len(layout[0]), device=x.device)
    sent = x.index_select(0, order // a.topk)
    received = x.new_empty((sum(in_splits), a.hidden))
    rx_slot = slot.new_empty(sum(in_splits))
    dist.all_to_all_single(received, sent, in_splits, out_splits)
    dist.all_to_all_single(rx_slot, slot[order], in_splits, out_splits)
    perm = torch.argsort(rx_slot)
    # Use the actual receive slots. searchsorted also works for empty experts.
    sorted_slots = rx_slot[perm]
    offsets = torch.searchsorted(
        sorted_slots, torch.arange(1, len(layout[0]) + 1, device=x.device)
    ).int()
    y = grouped(received[perm], w, offsets, a.hidden, a.mid, torch)
    local = torch.empty_like(y)
    local[perm] = y
    returned = torch.empty_like(sent)
    dist.all_to_all_single(returned, local, out_splits, in_splits)
    restored = torch.empty_like(returned)
    restored[order] = returned
    weights = torch.as_tensor(mix, device=x.device, dtype=x.dtype)
    return (restored.view(-1, a.topk, a.hidden) * weights.unsqueeze(-1)).sum(dim=1)


def bench(a, batches, calibration):
    import torch
    import torch.distributed as dist

    compare = a.deepinfer_src is not None
    policies = POLICIES
    if compare:
        from .deepinfer_eplb import Layout, Mirror, load

        if int(os.environ.get("LOCAL_WORLD_SIZE", 0)) != a.ranks:
            raise ValueError(
                "DeepInfer mirror comparison requires all ranks on one node"
            )
        upstream_policy, upstream_shuffle = load(a.deepinfer_src)
        policies = (*POLICIES, "upstream_policy", "upstream_mirror")

    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl")
    assert dist.get_world_size() == a.ranks
    base = placements(calibration, a, "linear")
    rows = []
    dtype = torch.bfloat16
    cap, width = a.experts // a.ranks, 3 * a.hidden * a.mid
    g = torch.Generator(device=dev).manual_seed(a.seed + rank)
    x = torch.randn((a.tokens, a.hidden), device=dev, dtype=dtype, generator=g) * 0.1
    owned = []
    for _ in range(a.layers):
        w = torch.empty((cap, width), device=dev, dtype=dtype)
        w.normal_(std=0.02, generator=g)
        owned.append(w)
    layout = base
    native_layout = Layout(upstream_policy, dev, a, torch) if compare else None
    mirror = (
        Mirror(upstream_shuffle, owned[0], a.ranks, torch, dist) if compare else None
    )
    sl = slice(rank * a.tokens, (rank + 1) * a.tokens)

    def replace(new, use_mirror=False):
        nonlocal layout
        if use_mirror:
            payload = mirror.replace(owned, layout, new)
            layout = new
            return payload
        payload = 0
        for layer in range(a.layers):
            owned[layer], size = migrate(
                owned[layer], layout[layer], new[layer], rank, torch, dist
            )
            payload += size
        layout = new
        return payload

    def run(batch):
        ids, mix, _ = batch
        y = x
        for layer in range(a.layers):
            # Each layer consumes the previous layer's output through a residual.
            y = y + forward(
                y,
                owned[layer],
                ids[layer],
                mix[layer][sl],
                layout[layer],
                rank,
                a,
                torch,
                dist,
            )
        return y

    try:
        reference = None
        for repeat in range(a.repeats):
            # For five arms, put each arm in a different position for each repeat.
            offset = (repeat * (2 if compare else 1)) % len(policies)
            order = policies[offset:] + policies[:offset]
            for policy in order:
                history = list(calibration)
                native = policy.startswith("upstream_")
                use_mirror = policy == "upstream_mirror"
                dynamic = policy == "dynamic" or native
                initial = (
                    native_layout(history) if native else placements(history, a, policy)
                )
                replace(initial, use_mirror)
                for _ in range(a.warmup):
                    out = run(batches[0])
                if reference is None:
                    reference = out.clone()
                torch.testing.assert_close(out, reference, atol=0.0005, rtol=0.01)
                if rank == 0:
                    print("WIDE_CHECK", repeat, policy, flush=True)
                for step, batch in enumerate(batches):
                    dist.barrier()
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    payload = 0
                    policy_s = migration_s = 0.0
                    if dynamic and step and step % a.interval == 0:
                        if native:
                            new = native_layout(history, layout)
                        else:
                            new = placements(history, a, policy, layout)
                        policy_s = time.perf_counter() - start
                        before = time.perf_counter()
                        payload = replace(new, use_mirror)
                        torch.cuda.synchronize()
                        migration_s = time.perf_counter() - before
                    out = run(batch)
                    torch.cuda.synchronize()
                    step_s = time.perf_counter() - start
                    if payload:
                        # Test the moved layout against linear on the same input.
                        cur = layout
                        replace(base)
                        torch.testing.assert_close(
                            run(batch), out, atol=0.0005, rtol=0.01
                        )
                        replace(cur, use_mirror)
                    values = torch.tensor(
                        [step_s, policy_s, migration_s], dtype=torch.float64, device=dev
                    )
                    dist.reduce(values, 0, op=dist.ReduceOp.MAX)
                    history = (*history[1:], batch[2])
                    if rank == 0:
                        elapsed, planning, moving = values.tolist()
                        row = dict(
                            policy=policy,
                            repeat=repeat,
                            step=step,
                            ms=elapsed * 1000,
                            policy_ms=planning * 1000,
                            migration_ms=moving * 1000,
                            migration_bytes=payload,
                        )
                        rows.append(row)
                        print(
                            "WIDE_STEP",
                            json.dumps(row, separators=(",", ":")),
                            flush=True,
                        )
        if rank == 0:
            a.output.write_text(json.dumps(rows, separators=(",", ":")) + "\n")
            print("WIDE_DONE", len(rows), flush=True)
    finally:
        dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("count", "bench"))
    p.add_argument("--tokens", type=int, default=512, help="Input tokens per rank")
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--layers", type=int, default=48)
    p.add_argument("--experts", type=int, default=512)
    p.add_argument("--topk", type=int, default=10)
    p.add_argument("--hidden", type=int, default=2560)
    p.add_argument("--mid", type=int, default=640)
    p.add_argument("--ranks", type=int, default=4)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=17)
    p.add_argument("--skew", choices=("stress", "mild"), default="stress")
    p.add_argument("--window", type=int, default=4)
    p.add_argument("--interval", type=int, default=4)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument(
        "--trace", type=Path, help="Optional calibration + evaluation .npy of top-k IDs"
    )
    p.add_argument(
        "--deepinfer-src",
        type=Path,
        help="Add upstream EPLB arms from a DeepInfer checkout",
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if (
        min(
            a.layers,
            a.experts,
            a.topk,
            a.hidden,
            a.mid,
            a.ranks,
            a.tokens,
            a.steps,
            a.repeats,
            a.window,
            a.interval,
            a.warmup,
        )
        < 1
    ):
        p.error("Sizes must be positive")
    if a.experts % a.ranks or a.topk > a.experts:
        p.error("experts must divide evenly into ranks, topk <= experts")
    if a.mode != "bench" and a.deepinfer_src is not None:
        p.error("--deepinfer-src is available in GPU bench mode only")
    a.trace_data = None
    if a.trace:
        a.trace_data = np.load(a.trace, mmap_mode="r", allow_pickle=False)
        expected = (a.window + a.steps, a.layers, a.ranks * a.tokens, a.topk)
        if (
            a.trace_data.shape != expected
            or a.trace_data.dtype.kind not in "iu"
            or a.trace_data.min() < 0
            or a.trace_data.max() >= a.experts
            or np.any(
                np.diff(np.sort(a.trace_data.astype(np.int64), axis=-1), axis=-1) == 0
            )
        ):
            p.error(f"Expected {expected} valid distinct logical top-k IDs")
    calibration = [traffic(a, i)[2] for i in range(-a.window, 0)]
    batches = [traffic(a, i) for i in range(a.steps)]
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if a.mode == "count":
        count(a, batches, calibration)
    else:
        import torch

        with torch.inference_mode():
            bench(a, batches, calibration)


if __name__ == "__main__":
    main()
