"""Eight reproducible pointwise fusion workloads; CUDA required."""
import argparse
import csv
import random
import statistics
import time
from pathlib import Path

import torch
import torch.nn as nn

from mini_jit_fusion import compile_fx

class ResidualGate(nn.Module):
    def forward(self, x, r):
        return torch.relu((x + r) * 0.5)

class GatedResidual(nn.Module):
    def forward(self, x, r):
        return (x + r) * torch.sigmoid(r)

class SwiGLUFragment(nn.Module):
    def forward(self, x, gate):
        return x * (gate * torch.sigmoid(gate))

class GeLUResidual(nn.Module):
    def forward(self, x, r):
        return torch.nn.functional.gelu(x + r)

class ScaleBiasRelu(nn.Module):
    def forward(self, x, bias):
        return torch.relu((x * 1.25) + bias)

class TwoStageGate(nn.Module):
    def forward(self, x, gate):
        a = x * torch.sigmoid(gate)
        return torch.relu(a * 0.75)

class FeedForwardFragment(nn.Module):
    def forward(self, x, residual):
        h = torch.nn.functional.gelu(x + residual)
        return h * torch.sigmoid(h)

class FourOpResidual(nn.Module):
    def forward(self, x, r):
        h = torch.relu(x + r)
        h = h * 0.5
        return h + x

CASES = [
    ("residual_gate", ResidualGate),
    ("gated_residual", GatedResidual),
    ("swiglu_fragment", SwiGLUFragment),
    ("gelu_residual", GeLUResidual),
    ("scale_bias_relu", ScaleBiasRelu),
    ("two_stage_gate", TwoStageGate),
    ("feedforward_fragment", FeedForwardFragment),
    ("four_op_residual", FourOpResidual),
]

def timed_pair(fn_a, fn_b, warmup, repeats):
    for _ in range(warmup):
        fn_a(); fn_b()
    torch.cuda.synchronize()
    a, b = [], []
    order = [0, 1] * repeats
    random.shuffle(order)
    for which in order:
        fn = fn_a if which == 0 else fn_b
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(); fn(); end.record(); end.synchronize()
        (a if which == 0 else b).append(start.elapsed_time(end))
    return statistics.median(a), statistics.median(b)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sizes", nargs="+", type=int, default=[262144, 1048576, 4194304])
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--output", default="benchmark-results/results.csv")
    args = p.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for this benchmark")
    rows = []
    for size in args.sizes:
        x = torch.randn(size, device="cuda", dtype=torch.float32)
        r = torch.randn_like(x)
        for name, cls in CASES:
            module = cls().cuda()
            fused = compile_fx(module)
            eager_fn = lambda: module(x, r)
            fused_fn = lambda: fused(x, r)
            expected, actual = eager_fn(), fused_fn()
            torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-4)
            eager_ms, fused_ms = timed_pair(eager_fn, fused_fn, args.warmup, args.repeats)
            graph = torch.fx.symbolic_trace(module)
            pointwise_nodes = [n for n in graph.graph.nodes if n.op == "call_function"]
            pointwise_ops = len(pointwise_nodes)
            bytes_per_tensor = x.numel() * x.element_size()

            def tensor_node_uses(value):
                if isinstance(value, torch.fx.Node):
                    return 1
                if isinstance(value, (tuple, list)):
                    return sum(tensor_node_uses(v) for v in value)
                if isinstance(value, dict):
                    return sum(tensor_node_uses(v) for v in value.values())
                return 0

            # Logical eager traffic: count tensor operands read by each FX op
            # plus one materialized tensor write per op. Scalar constants do not
            # count as tensor traffic. This remains an estimate, not a DRAM counter.
            eager_tensor_reads = sum(
                tensor_node_uses(n.args) + tensor_node_uses(n.kwargs)
                for n in pointwise_nodes
            )
            eager_bytes = (eager_tensor_reads + pointwise_ops) * bytes_per_tensor
            # Fused kernel reads each graph input once and writes the final output.
            fused_bytes = (len([n for n in graph.graph.nodes if n.op == "placeholder"]) + 1) * bytes_per_tensor
            rows.append({
                "case": name, "elements": size, "dtype": "float32",
                "pointwise_ops": pointwise_ops, "eager_ms": eager_ms,
                "fused_ms": fused_ms, "speedup": eager_ms / fused_ms,
                "estimated_eager_bytes": eager_bytes,
                "estimated_fused_bytes": fused_bytes,
                "estimated_traffic_reduction_pct": 100 * (1 - fused_bytes / eager_bytes),
            })
            print(rows[-1])
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {path}")

if __name__ == "__main__":
    main()
