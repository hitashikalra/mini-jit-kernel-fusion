# Colab T4 benchmark results

## Environment
- GPU: NVIDIA Tesla T4
- Python: 3.13.16
- PyTorch: 2.14.1+cu130
- CUDA runtime: 13.0
- Triton: 3.8.0
- Dtype: float32
- Shapes: 262,144; 1,048,576; 4,194,304 elements
- Workloads: 8 pointwise transformer-style fragments
- Warmup: 30 iterations
- Timed repetitions: 100 per implementation and workload/shape
- Timing: CUDA events; eager/fused order randomized within paired rounds
- Correctness: output compared with eager PyTorch before timing

## Summary
- 24 workload/shape combinations completed with correctness checks.
- Median speedup across the 24 combinations: **1.6605x**.
- Fused implementation was faster in **21 of 24** combinations.
- Median per-workload speedup ranged from **1.1735x** (GELU residual) to **2.1174x** (four-op residual).
- At 262,144 elements, 5/8 workloads were faster; at 1,048,576 and 4,194,304 elements, all 8 workloads were faster.
- Median estimated logical traffic reduction: **62.5%**.

## Per-workload medians

| Workload | Median speedup | Estimated logical traffic reduction |
|---|---:|---:|
| feedforward_fragment | 2.087x | 70.00% |
| four_op_residual | 2.117x | 70.00% |
| gated_residual | 1.804x | 62.50% |
| gelu_residual | 1.174x | 40.00% |
| residual_gate | 1.284x | 57.14% |
| scale_bias_relu | 1.607x | 57.14% |
| swiglu_fragment | 1.714x | 62.50% |
| two_stage_gate | 1.877x | 66.67% |

## Traffic accounting and limitations

The traffic columns are **logical tensor-read/write estimates**, not profiler-measured DRAM bytes. The eager estimate counts tensor operands read by each FX pointwise operation plus one tensor write per operation. Scalar constants are not counted as tensor reads. The fused estimate counts each graph input read once plus one final output write.

This is a model of intermediate tensor materialization eliminated by fusion. It does not account for cache hits, compiler transformations in eager PyTorch, allocator behavior, physical memory transactions, or actual DRAM traffic. Do not describe these values as hardware-measured memory bandwidth or DRAM traffic.

The eight workloads are transformer-style pointwise fragments, not eight full transformer blocks. Results are specific to this T4 environment and these float32 shapes. Small workloads showed three latency regressions, so the speedup is not universal. No comparison against torch.compile or another fused compiler is included.

## Reproduction

Run:

```bash
python benchmarks/bench_fusion.py --sizes 262144 1048576 4194304 --warmup 30 --repeats 100 --output benchmark-results/colab-results-v2.csv
```

See `colab-results-v2.csv` for all 24 rows.
