# Mini JIT Kernel Fusion

A small educational compiler that traces pointwise PyTorch modules with PyTorch FX
and lowers supported graphs into a single Triton kernel.

## Current scope
- FX-traced add, subtract, multiply, divide, ReLU, sigmoid, and GELU.
- One output tensor; contiguous inputs with identical shape and dtype.
- One Triton launch for supported graphs.
- Explicit rejection of unsupported graph nodes and layouts.

Not implemented yet: broadcasting, reductions, layer normalization, attention,
dynamic shapes, autotuning, and multi-output graphs.

## Install
    pip install -e ".[gpu,dev]"

A CUDA-capable PyTorch + Triton environment is required to execute fused kernels.

## Example
    import torch
    import torch.nn as nn
    from mini_jit_fusion import compile_fx

    class BlockFragment(nn.Module):
        def forward(self, x, residual):
            return torch.relu((x + residual) * 0.5)

    x = torch.randn(1_000_000, device="cuda")
    r = torch.randn_like(x)
    fused = compile_fx(BlockFragment().cuda())
    y = fused(x, r)
    torch.testing.assert_close(y, BlockFragment().cuda()(x, r))

## Measurement policy
Benchmarks will compare eager PyTorch with fused execution using CUDA events,
warmups, repeated measurements, and correctness checks. Logical bytes moved
(tensor reads/writes) are estimates; hardware DRAM traffic must be reported
separately if collected with a profiler. No speedup or memory-traffic claim is
made until benchmarks are run and results are saved.

Initial compiler scaffold. See docs/ROADMAP.md for the implementation plan.
