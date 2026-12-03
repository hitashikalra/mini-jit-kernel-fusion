# CUDA Graph replay benchmark report

## Environment and scope

- GPU: NVIDIA Tesla T4 (Google Colab)
- Python 3.13.16; PyTorch 2.14.1+cu130; CUDA 13.0; Triton 3.8.0
- dtype: float32
- Shapes: 262,144; 1,048,576; 4,194,304 elements
- Workloads: eight transformer-style pointwise fragments
- Implementations: eager PyTorch, `torch.compile`, custom FX-to-Triton fusion
- Warmup: 30 calls; each CUDA Graph captured 100 calls; 30 replay rounds
- Implementations were replayed in randomized order within each round
- Reported per-call latency is graph replay time divided by 100 calls
- The script checks compiled outputs against eager PyTorch before capture

## Results

Ratios are computed for each matching workload and size from the median per-call latencies, then summarized using the median of those 24 paired ratios.

| Comparison | Median paired speedup |
|---|---:|
| Custom Triton vs eager PyTorch | **2.808x** |
| Custom Triton vs `torch.compile` | **1.035x** |
| `torch.compile` vs eager PyTorch | **2.696x** |

Custom Triton was faster than eager PyTorch in **24/24** workload/size pairs and faster than `torch.compile` in **23/24** pairs.

### Triton vs `torch.compile` by tensor size

| Elements | Median paired speedup |
|---:|---:|
| 262,144 | 1.032x |
| 1,048,576 | 1.031x |
| 4,194,304 | 1.067x |

### Interpretation

The CUDA Graph result is a more conservative comparison of steady-state replay behavior than the earlier individual-call benchmark. The earlier benchmark's median paired ratio was 1.585x; under CUDA Graph replay the median paired ratio is 1.035x. This indicates that the earlier measured advantage was strongly affected by launch/timing overhead and should not be used as the headline comparison.

The custom Triton implementation has a modest ~3.5% median advantage over `torch.compile` under this CUDA Graph setup. One of the 24 pairs is effectively a tie/slight regression, so avoid saying it wins every workload.

## Timing spread

The CSV includes P10 and P90 replay latency across the 30 rounds for every implementation/workload/size. These are within-run replay-round percentiles, not independent-run confidence intervals. A second fresh runtime/session would be useful to establish run-to-run repeatability.

## Limitations

- One Colab Tesla T4 session; no cross-GPU generalization.
- Eight pointwise transformer-style fragments, not complete transformer blocks.
- Graph replay excludes graph capture and compilation costs; this is steady-state execution.
- The test does not measure DRAM traffic or prove a specific memory-traffic reduction.
- Results are specific to the exact software versions and benchmark implementation above.

## Reproduction

```bash
python benchmarks/bench_cuda_graphs.py \
  --sizes 262144 1048576 4194304 \
  --warmup 30 \
  --graph-calls 100 \
  --rounds 30 \
  --output benchmark-results/cuda-graph-comparison.csv
```

Raw measurements are generated as `benchmark-results/cuda-graph-comparison.csv`.
