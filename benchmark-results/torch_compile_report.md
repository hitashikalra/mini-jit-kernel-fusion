# Three-way GPU benchmark: eager vs Inductor vs custom Triton

## Environment and workload
- GPU: NVIDIA Tesla T4
- Python: 3.13.16
- PyTorch: 2.14.1+cu130
- CUDA runtime: 13.0
- Triton: 3.8.0
- dtype: float32
- Element counts: 262,144; 1,048,576; 4,194,304
- Eight transformer-style pointwise fragments; 24 workload/shape combinations
- Warmup: 30 calls per implementation; 100 timed calls per implementation and case
- CUDA-event timing with randomized interleaving of implementation calls
- Eager PyTorch used as the correctness reference for both compiled outputs

## Results from the supplied CSV
- Median of per-row Triton / torch.compile latency ratios: **1.585x**.
- Median of per-row Triton / eager latency ratios: **1.547x**.
- Median of per-row eager / torch.compile latency ratios: **1.004x**.
- Custom Triton was faster than torch.compile in **24/24** rows.
- Custom Triton was faster than eager PyTorch in **21/24** rows.
- torch.compile was faster than eager PyTorch in **12/24** rows.

The ratio above is computed per row (same workload and element count), then summarized by the median. It is not calculated by dividing independent medians of latency columns.

## Median Triton advantage over torch.compile by size

| Elements | Median paired speedup |
|---:|---:|
| 262,144 | 1.855x |
| 1,048,576 | 1.585x |
| 4,194,304 | 1.290x |

## Median Triton advantage over torch.compile by workload

| Workload | Median paired speedup |
|---|---:|
| residual_gate | 1.842x |
| gated_residual | 1.562x |
| swiglu_fragment | 1.597x |
| gelu_residual | 1.538x |
| scale_bias_relu | 1.604x |
| two_stage_gate | 1.591x |
| feedforward_fragment | 1.579x |
| four_op_residual | 1.536x |

## Interpretation and limitations

These are initial measurements from one Colab T4 session. They are encouraging but should not be presented as definitive cross-device or production results. In particular, the custom Triton implementation is a narrow FX-to-Triton pointwise fusion compiler; the test cases are transformer-style fragments, not full transformer blocks.

The benchmark's timing method uses one CUDA event pair per invocation and randomizes implementation order. For stronger evidence, repeat across fresh runs, use CUDA Graph replay or batched event timing to reduce launch/timer overhead, report dispersion (not only medians), and verify clock/thermal stability. A separate comparison against torch.compile with matched compilation settings and inspection of generated kernels would strengthen the conclusion.

Compilation time is excluded from steady-state latency. This comparison does not establish lower memory traffic or measured DRAM bandwidth. No resume claim should imply full transformer-block coverage or hardware-measured memory savings based on this benchmark alone.

## Reproduction

```bash
python benchmarks/bench_torch_compile.py --sizes 262144 1048576 4194304 --warmup 30 --repeats 100 --output benchmark-results/torch-compile-comparison.csv
```

Raw data: [torch-compile-comparison.csv](torch-compile-comparison.csv)
