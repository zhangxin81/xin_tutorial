"""Load the two upstream EPLB modules without starting the inference engine."""

import importlib.util
import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np


@contextmanager
def _source_import(source):
    sys.path.insert(0, str(source))
    try:
        import deepinfer

        if source not in Path(deepinfer.__file__).resolve().parents:
            raise ValueError("The imported DeepInfer package is not from the checkout")
        yield
    finally:
        sys.path.pop(0)


def load(source):
    source = source.resolve()
    base = source / "deepinfer/model_executor/eplb"

    def module(name):
        spec = importlib.util.spec_from_file_location(
            f"_deepinfer_eplb_{name}", base / f"{name}.py"
        )
        obj = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(obj)
        return obj

    with _source_import(source):
        return module("policy"), module("shuffle")


def layout_score(history, layout):
    """Sum the largest rank count in each step, independently per layer."""
    steps, layers, _ = history.shape
    ranks, slots = layout.shape[1:]
    ordered = history.gather(2, layout.flatten(1).expand(steps, -1, -1).long())
    if ranks * slots > history.shape[-1]:
        physical = layout.flatten(1).long()
        copies = history.new_zeros((layers, history.shape[-1]))
        copies.scatter_add_(1, physical, physical.new_ones(physical.shape))
        ordered = ordered / copies.gather(1, physical)
    return ordered.reshape(steps, layers, ranks, slots).sum(-1).amax(-1).sum(0)


class Layout:
    def __init__(self, upstream, device, args, torch):
        self.upstream = upstream
        self.device = device
        self.ranks = args.ranks
        self.capacity = (args.experts + getattr(args, "extra", 0)) // args.ranks
        self.torch = torch

    def __call__(self, history, previous=None):
        torch = self.torch
        counts = torch.from_numpy(np.stack(history)).to(self.device)
        result, _, _ = self.upstream.rebalance_experts_global(
            counts, self.ranks * self.capacity, self.capacity
        )
        result = result.reshape(-1, self.ranks, self.capacity)
        if previous is not None:
            old = torch.as_tensor(previous, dtype=result.dtype, device=self.device)
            keep = layout_score(counts, result) >= 0.95 * layout_score(counts, old)
            result = torch.where(keep[:, None, None], old, result)
        return result.tolist()


class Mirror:
    """Allocate one shared layer, reused by the original upstream shuffle."""

    def __init__(self, upstream, exemplar, ranks, torch, dist):
        from torch.distributed import _symmetric_memory as symm_mem

        self.upstream = upstream
        self.dist = dist
        self.torch = torch
        self.mirror = symm_mem.empty(
            exemplar.shape, dtype=exemplar.dtype, device=exemplar.device
        )
        self.handle = symm_mem.rendezvous(self.mirror, group=dist.group.WORLD)
        self.buffers = [
            [self.handle.get_buffer(r, self.mirror.shape, self.mirror.dtype)]
            for r in range(ranks)
        ]

    def replace(self, weights, old, new):
        changed = [i for i, (x, y) in enumerate(zip(old, new)) if x != y]
        if not changed:
            return 0
        torch = self.torch
        # Keep unchanged layers out for both migration algorithms.
        before = torch.tensor([old[i] for i in changed]).flatten(1)
        after = torch.tensor([new[i] for i in changed]).flatten(1)
        self.upstream.expert_model_parallel_shuffle_inplace_intranode(
            self.buffers,
            before,
            [[weights[i]] for i in changed],
            after,
            self.dist.group.WORLD,
        )
        # A destination fetches each missing expert once, even with local duplicates.
        moved = sum(
            len(set(n) - set(o)) for i in changed for o, n in zip(old[i], new[i])
        )
        return moved * weights[0].shape[1] * weights[0].element_size()
