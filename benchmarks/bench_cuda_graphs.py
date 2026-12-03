"""CUDA Graph replay benchmark: eager PyTorch, Inductor, and custom Triton.

Each captured graph contains multiple invocations of one implementation. Timing
measures graph replay, then divides by the number of captured invocations to
estimate steady-state per-call latency while reducing Python launch overhead.
"""
import argparse
import csv
import random
import statistics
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


def capture_repeated(fn, graph_calls):
    """Capture graph_calls invocations; return graph and normalized call count."""
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(graph_calls):
            fn()
    torch.cuda.synchronize()
    return graph


def measure_graph(graph, graph_calls, rounds):
    """Return per-call milliseconds for each graph replay round."""
    samples = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(rounds):
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / graph_calls)
    return samples


def percentile(values, fraction):
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))
    return ordered[index]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", nargs="+", type=int,
                        default=[262144, 1048576, 4194304])
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--graph-calls", type=int, default=100)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--output", default="benchmark-results/cuda-graph-comparison.csv")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    if args.graph_calls < 1 or args.rounds < 2:
        raise SystemExit("--graph-calls must be >=1 and --rounds must be >=2")

    rows = []
    for size in args.sizes:
        x = torch.randn(size, device="cuda", dtype=torch.float32)
        r = torch.randn_like(x)
        for name, cls in CASES:
            module = cls().cuda()
            eager_fn = lambda: module(x, r)
            compiled_module = torch.compile(module)
            compile_fn = lambda: compiled_module(x, r)
            triton_module = compile_fx(module)
            triton_fn = lambda: triton_module(x, r)

            # Trigger compilation and validate outputs before graph capture.
            for fn in (eager_fn, compile_fn, triton_fn):
                for _ in range(args.warmup):
                    fn()
            torch.cuda.synchronize()
            reference = eager_fn()
            torch.testing.assert_close(compile_fn(), reference, rtol=2e-4, atol=2e-4)
            torch.testing.assert_close(triton_fn(), reference, rtol=2e-4, atol=2e-4)
            torch.cuda.synchronize()

            functions = {
                "eager": eager_fn,
                "torch_compile": compile_fn,
                "triton_fusion": triton_fn,
            }
            graphs = {
                label: capture_repeated(fn, args.graph_calls)
                for label, fn in functions.items()
            }

            all_samples = {label: [] for label in functions}
            for _ in range(args.rounds):
                order = list(functions)
                random.shuffle(order)
                for label in order:
                    all_samples[label].extend(
                        measure_graph(graphs[label], args.graph_calls, 1)
                    )

            medians = {
                label: statistics.median(samples)
                for label, samples in all_samples.items()
            }
            for label, samples in all_samples.items():
                row = {
                    "case": name,
                    "elements": size,
                    "dtype": "float32",
                    "implementation": label,
                    "graph_calls": args.graph_calls,
                    "rounds": args.rounds,
                    "median_ms_per_call": medians[label],
                    "p10_ms_per_call": percentile(samples, 0.10),
                    "p90_ms_per_call": percentile(samples, 0.90),
                }
                rows.append(row)

            ratios = {
                "triton_vs_eager": medians["eager"] / medians["triton_fusion"],
                "triton_vs_torch_compile": (
                    medians["torch_compile"] / medians["triton_fusion"]
                ),
                "torch_compile_vs_eager": (
                    medians["eager"] / medians["torch_compile"]
                ),
            }
            print({
                "case": name,
                "elements": size,
                "median_ms": medians,
                "speedup_ratios": ratios,
            })

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {output}")


if __name__ == "__main__":
    main()
