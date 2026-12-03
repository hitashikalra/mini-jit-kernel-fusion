# Roadmap

1. Establish a correct FX-to-Triton path for supported pointwise operators.
2. Add graph coverage and negative tests; reject unsupported semantics safely.
3. Add representative transformer-style pointwise fragments and eight benchmark cases.
4. Compare eager PyTorch and fused execution with paired CUDA-event timing.
5. Report logical bytes eliminated by fusion and, where available, profiler-measured DRAM bytes.
6. Add reproducible Colab validation and CI.

A result is only reported for the exact hardware, shapes, dtypes, and repetitions
that were measured. The resume target of 22% lower memory traffic is a target,
not a measured result.
