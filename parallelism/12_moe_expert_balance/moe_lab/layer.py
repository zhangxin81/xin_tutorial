"""Real expert-parallel SwiGLU: dispatch -> local FFNs -> return -> combine."""

import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .placement import physical_routes, validate


def expert_weights(e, hidden, intermediate, device, dtype):
    generator = torch.Generator().manual_seed(1000 + e)
    shapes = [(hidden, intermediate), (hidden, intermediate), (intermediate, hidden)]
    return [
        (torch.randn(shape, generator=generator) / shape[0] ** 0.5).to(
            device=device, dtype=dtype
        )
        for shape in shapes
    ]


def ffn(x, weights):
    gate, up, down = weights
    return (F.silu(x @ gate) * (x @ up)) @ down


class MoE:
    def __init__(self, layout, hidden, intermediate, device, dtype):
        self.rank = dist.get_rank()
        self.ranks = dist.get_world_size()
        self.experts = max(e for row in layout for e in row) + 1
        validate(layout, self.experts)
        self.layout = [row.copy() for row in layout]
        self.device = device
        self.hidden = hidden
        self.intermediate = intermediate
        self.weights = [
            expert_weights(e, hidden, intermediate, device, dtype)
            for e in layout[self.rank]
        ]

    def sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def migrate(self, layout):
        """Broadcast one old expert at a time; install weights before layout.

        shortcut: broadcast reaches all ranks; production uses selective P2P
        and overlaps transfers. Temporary space is one expert plus new slots.
        """
        validate(layout, self.experts)
        if len(layout) != self.ranks or len(layout[0]) != len(self.weights):
            raise ValueError("Migration cannot change the physical slot budget")
        self.sync()
        start = time.perf_counter()
        target = [None] * len(self.weights)
        copied_bytes = 0
        for slot, e in enumerate(layout[self.rank]):
            if self.layout[self.rank][slot] == e:
                target[slot] = self.weights[slot]
        for e in range(self.experts):
            needed = any(
                new == e and self.layout[r][s] != e
                for r, row in enumerate(layout)
                for s, new in enumerate(row)
            )
            if not needed:
                continue
            owner = next(r for r, row in enumerate(self.layout) if e in row)
            source_slot = self.layout[owner].index(e)
            for matrix in range(3):
                buffer = self.weights[0][matrix].new_empty(
                    self.weights[0][matrix].shape
                )
                if self.rank == owner:
                    buffer.copy_(self.weights[source_slot][matrix])
                dist.broadcast(buffer, src=owner)
                copied_bytes += buffer.numel() * buffer.element_size()
                for slot, new in enumerate(layout[self.rank]):
                    if new == e and target[slot] is None:
                        target[slot] = [None] * 3
                    if new == e and self.layout[self.rank][slot] != e:
                        target[slot][matrix] = buffer.clone()
        self.sync()
        if any(w is None or any(m is None for m in w) for w in target):
            raise RuntimeError("Incomplete weight migration")
        self.weights = target
        self.layout = [row.copy() for row in layout]
        return (time.perf_counter() - start) * 1000, copied_bytes

    def forward(self, x, ids, topk_weights):
        capacity = len(self.weights)
        physical = physical_routes(ids, self.layout, self.rank)
        flat = [p for row in physical for p in row]
        order = sorted(range(len(flat)), key=lambda i: flat[i] // capacity)
        send_counts = [sum(p // capacity == r for p in flat) for r in range(self.ranks)]
        sizes = torch.tensor(send_counts, device=self.device, dtype=torch.int64)
        received_sizes = torch.empty_like(sizes)
        dist.all_to_all_single(received_sizes, sizes)
        recv_counts = received_sizes.cpu().tolist()
        topk = len(ids[0])
        indices = torch.tensor(order, device=self.device)
        packed_x = x.repeat_interleave(topk, dim=0)[indices].contiguous()
        packed_slot = torch.tensor(
            [flat[i] % capacity for i in order], device=self.device, dtype=torch.int64
        )
        received_x = x.new_empty((sum(recv_counts), x.shape[1]))
        received_slot = packed_slot.new_empty(sum(recv_counts))
        dist.all_to_all_single(received_x, packed_x, recv_counts, send_counts)
        dist.all_to_all_single(received_slot, packed_slot, recv_counts, send_counts)
        slots = received_slot.cpu().tolist()
        groups = [
            torch.tensor(
                [i for i, s in enumerate(slots) if s == slot],
                device=self.device,
                dtype=torch.int64,
            )
            for slot in range(capacity)
        ]
        output = torch.empty_like(received_x)
        start = time.perf_counter()
        if self.device.type == "cuda":
            begin, end = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            begin.record()
        for slot, positions in enumerate(groups):
            if positions.numel():
                output[positions] = ffn(received_x[positions], self.weights[slot])
        if self.device.type == "cuda":
            end.record()
            end.synchronize()
            expert_ms = begin.elapsed_time(end)
        else:
            expert_ms = (time.perf_counter() - start) * 1000
        returned = torch.empty_like(packed_x)
        dist.all_to_all_single(returned, output, send_counts, recv_counts)
        restored = torch.empty_like(returned)
        restored[indices] = returned
        weighted = restored.view(len(ids), topk, -1) * torch.tensor(
            topk_weights, device=self.device, dtype=x.dtype
        ).unsqueeze(-1)
        combined = weighted.sum(dim=1)
        logical_counts = torch.zeros(
            self.experts, device=self.device, dtype=torch.int64
        )
        for slot, positions in enumerate(groups):
            logical_counts[self.layout[self.rank][slot]] += positions.numel()
        dist.all_reduce(logical_counts)
        return (
            combined,
            expert_ms,
            [len(g) for g in groups],
            logical_counts.cpu().tolist(),
        )


def reference(x, ids, topk_weights, experts, intermediate):
    """Independent dense-by-expert reference, no physical placement."""
    result = torch.zeros_like(x)
    for e in range(experts):
        tokens, weights = [], []
        for i, row in enumerate(ids):
            for k, selected in enumerate(row):
                if selected == e:
                    tokens.append(i)
                    weights.append(topk_weights[i][k])
        if not tokens:
            continue
        index = torch.tensor(tokens, device=x.device)
        w = expert_weights(e, x.shape[1], intermediate, x.device, x.dtype)
        values = ffn(x[index], w) * torch.tensor(
            weights, device=x.device, dtype=x.dtype
        ).unsqueeze(-1)
        result.index_add_(0, index, values)
    return result
