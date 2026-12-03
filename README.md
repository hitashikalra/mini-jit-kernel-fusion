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

## Initial Colab T4 results

An initial validation run completed on an NVIDIA Tesla T4 using float32 inputs,
three element counts (262,144; 1,048,576; 4,194,304), and eight transformer-style
pointwise fragments. Across 24 workload/shape combinations, the median speedup
against eager PyTorch was **1.66x**, with the fused kernel faster in 21/24 cases.

The median **estimated logical tensor-traffic reduction** was 62.5%. This is a
read/write accounting model for eliminated intermediate tensors, not a
hardware-profiler measurement of DRAM traffic. The workloads are pointwise
fragments, not complete transformer blocks. Three of eight smallest-shape
cases were slower with fusion.

Full measurements and methodology:
- [Raw 24-row CSV](benchmark-results/colab-results-v2.csv)
- [Benchmark report](benchmark-results/colab_t4_report.md)

Environment: Python 3.13.16, PyTorch 2.14.1+cu130, CUDA 13.0, Triton 3.8.0,
NVIDIA Tesla T4. Results are specific to this environment and the tested shapes.

## Comparing with torch.compile

The comparison harness measures three implementations on identical inputs:
eager PyTorch, `torch.compile` (default Inductor backend), and this project's
FX-to-Triton kernel. Compilation/warmup occurs before timed samples, and both
compiled outputs are checked against eager PyTorch.

Run on a CUDA GPU:

```bash
python benchmarks/bench_torch_compile.py --warmup 30 --repeats 100
```

This is a separate benchmark from the eager-vs-custom-kernel results above.
Do not combine the two result sets. Record the exact GPU and software versions.

## Three-way comparison: eager vs torch.compile vs custom Triton

An initial Colab Tesla T4 run compared eager PyTorch, PyTorch Inductor
(`torch.compile`), and the project's FX-to-Triton compiler on the same eight
pointwise fragments at three float32 sizes (24 paired workload/shape rows).

Using the median of per-row latency ratios:
- Custom Triton vs `torch.compile`: **1.585x**.
- Custom Triton vs eager PyTorch: **1.547x**.
- `torch.compile` vs eager PyTorch: **1.004x**.
- Custom Triton was faster than `torch.compile` in **24/24** rows and faster
  than eager PyTorch in **21/24** rows.

These are preliminary, single-session T4 results, not cross-device claims.
The workloads are transformer-style pointwise fragments, not complete
transformer blocks. Timing uses CUDA events around individual calls; further
repeated runs and lower-overhead timing (e.g. CUDA Graph replay) are needed
before treating the measured ratios as definitive.

- [Raw three-way CSV](benchmark-results/torch-compile-comparison.csv)
- [Three-way benchmark report](benchmark-results/torch_compile_report.md)

## CUDA Graph replay benchmark

To reduce Python launch overhead in the three-way comparison, use the CUDA
Graph replay harness. Each captured graph contains repeated calls to one
implementation; replay timing is normalized by the number of calls captured.
The script reports median, P10, and P90 per-call latency over randomized
implementation order.

```bash
python benchmarks/bench_cuda_graphs.py --warmup 30 --graph-calls 100 --rounds 30
```

This measures steady-state graph replay, not ordinary eager launch latency.
CUDA Graph capture can change allocator and execution behavior, so report these
results separately from `bench_torch_compile.py`. Graph capture and compilation
are excluded from the timed replay interval. Check correctness before capture;
the script does this for each workload and size.

## CUDA Graph replay results (Tesla T4)

Two independent Colab Tesla T4 sessions compared eager PyTorch, `torch.compile`,
and custom Triton on eight transformer-style pointwise fragments at three
float32 sizes. Each graph captured 100 calls and was replayed for 30 randomized
rounds.

Median paired speedups (first run / fresh-session repeat):
- Custom Triton vs eager PyTorch: **2.808x / 2.809x**.
- Custom Triton vs `torch.compile`: **1.035x / 1.032x**.
- `torch.compile` vs eager PyTorch: **2.696x / 2.667x**.

Across the 48 workload/size pairs from both sessions, the median paired
Triton-vs-`torch.compile` speedup was **1.033x**. Triton beat eager in 24/24
pairs in each run; it beat `torch.compile` in 23/24 pairs in the first run and
24/24 in the repeat.

This is a modest ~3.3% median steady-state advantage over Inductor on this
specific T4 setup. The earlier 1.585x individual-call comparison was sensitive
to launch/timing overhead and should not be used as the headline claim. These
are pointwise transformer-style fragments, not full transformer blocks; the
benchmark does not measure DRAM traffic or prove memory-traffic reduction.

See [CUDA Graph benchmark report](benchmark-results/cuda_graph_report.md)
for methodology, repeatability analysis, and limitations. Raw first-run
measurements: [CSV](benchmark-results/cuda-graph-comparison.csv).
