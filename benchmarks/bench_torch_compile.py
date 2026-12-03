"""Compare eager PyTorch, torch.compile/Inductor, and this project's Triton fusion."""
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

def timed_three(functions, warmup, repeats):
    for _ in range(warmup):
        for fn in functions:
            fn()
    torch.cuda.synchronize()
    samples = [[] for _ in functions]
    order = [i for i in range(len(functions)) for _ in range(repeats)]
    random.shuffle(order)
    for index in order:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        functions[index]()
        end.record()
        end.synchronize()
        samples[index].append(start.elapsed_time(end))
    return [statistics.median(values) for values in samples]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", nargs="+", type=int, default=[262144, 1048576, 4194304])
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--output", default="benchmark-results/torch-compile-comparison.csv")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    if not hasattr(torch, "compile"):
        raise SystemExit("This PyTorch build does not expose torch.compile")

    rows = []
    for size in args.sizes:
        x = torch.randn(size, device="cuda", dtype=torch.float32)
        r = torch.randn_like(x)
        for name, cls in CASES:
            module = cls().cuda()
            eager_fn = lambda: module(x, r)
            # Compilation happens before timing; warmup triggers Inductor compilation.
            compiled_module = torch.compile(module)
            compiled_fn = lambda: compiled_module(x, r)
            triton_module = compile_fx(module)
            triton_fn = lambda: triton_module(x, r)

            eager_out = eager_fn()
            compiled_out = compiled_fn()
            triton_out = triton_fn()
            torch.cuda.synchronize()
            torch.testing.assert_close(compiled_out, eager_out, rtol=2e-4, atol=2e-4)
            torch.testing.assert_close(triton_out, eager_out, rtol=2e-4, atol=2e-4)

            medians = timed_three(
                [eager_fn, compiled_fn, triton_fn], args.warmup, args.repeats
            )
            eager_ms, compile_ms, triton_ms = medians
            row = {
                "case": name,
                "elements": size,
                "dtype": "float32",
                "eager_ms": eager_ms,
                "torch_compile_ms": compile_ms,
                "triton_fusion_ms": triton_ms,
                "torch_compile_speedup_vs_eager": eager_ms / compile_ms,
                "triton_speedup_vs_eager": eager_ms / triton_ms,
                "triton_speedup_vs_torch_compile": compile_ms / triton_ms,
            }
            rows.append(row)
            print(row)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} rows to {output}")

if __name__ == "__main__":
    main()
