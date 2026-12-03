# CUDA Graph replay benchmark report

## Environment and scope

- GPU: NVIDIA Tesla T4 (Google Colab)
- Python 3.13.16; PyTorch 2.14.1+cu130; CUDA 13.0; Triton 3.8.0
- dtype: float32
- Sizes: 262,144; 1,048,576; 4,194,304 elements
- Workloads: eight transformer-style pointwise fragments
- Implementations: eager PyTorch, `torch.compile`, custom FX-to-Triton fusion
- Warmup: 30 calls; each CUDA Graph captured 100 calls; 30 replay rounds
- Implementations were replayed in randomized order
- Per-call latency is graph replay time divided by 100 calls
- Compiled outputs were checked against eager PyTorch before capture

## Independent-session repeatability

The benchmark was run in two separate Colab runtime sessions on Tesla T4.
Each session produced 24 workload/size pairs (8 workloads x 3 sizes).

Ratios are calculated within each matching workload/size pair using the
implementation median latencies, then summarized with the median of those
paired ratios.

| Comparison | First run | Fresh-session repeat |
|---|---:|---:|
| Triton vs eager PyTorch | 2.808x | 2.809x |
| Triton vs `torch.compile` | 1.035x | 1.032x |
| `torch.compile` vs eager | 2.696x | 2.667x |

- Triton was faster than eager in 24/24 pairs in both sessions.
- Triton was faster than `torch.compile` in 23/24 pairs in the first run
  and 24/24 pairs in the repeat.
- Median Triton-vs-`torch.compile` paired speedup across all 48 pairs from
  both sessions: **1.033x**.
- Per-size median Triton-vs-`torch.compile` speedup in the repeat:
  1.029x (262,144), 1.030x (1,048,576), and 1.067x (4,194,304).

The two sessions show close agreement in aggregate: the median paired
Triton-vs-`torch.compile` ratio changed by less than 0.3% between sessions.
Individual workload ratios varied more, so retain per-workload results when
making detailed comparisons.

## Interpretation

Under CUDA Graph replay, custom Triton provides a modest ~3.3% median
steady-state advantage over `torch.compile` on this T4 setup. The much larger
1.585x result from the earlier individual-call benchmark should not be used
as the headline comparison: it was sensitive to launch/timing overhead.

Triton was consistently much faster than eager PyTorch in these pointwise
fragments, but PyTorch Inductor also removes much of eager's overhead. The
incremental advantage of the custom compiler over Inductor is therefore small.

## Limitations

- Two Colab sessions on the same Tesla T4 are a useful repeatability check,
  not evidence of cross-GPU generalization.
- The workloads are eight transformer-style pointwise fragments, not complete
  transformer blocks.
- CUDA Graph replay excludes compilation and graph-capture costs and measures
  steady-state execution only.
- This benchmark does not measure DRAM traffic or establish a measured
  memory-traffic reduction.
- Timing percentiles are within-session replay-round percentiles, not
  confidence intervals across independent machines.

## Reproduction

```bash
python benchmarks/bench_cuda_graphs.py \
  --sizes 262144 1048576 4194304 \
  --warmup 30 \
  --graph-calls 100 \
  --rounds 30 \
  --output benchmark-results/cuda-graph-comparison.csv
```

The fresh-session repeat is preserved separately as
`benchmark-results/cuda-graph-repeat.csv`.
