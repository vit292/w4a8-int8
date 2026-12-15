# W4A8 MoE for SGLang on NVIDIA Ampere

**Up to 1.77× prefill speedup over Marlin W4A16 · MXFP4 → INT8 · Gluon / SM80 · Apache-2.0**

An INT8 kernel for MXFP4 experts running on Ampere tensor cores (SM80). The implementation uses Gluon with explicit memory layouts, `cp.async`, and `m16n8k32` MMA instructions. Weights remain packed at 4 bits and are unpacked into INT8 in registers. Activations are quantized to INT8 in groups of 128 channels. SGLang's `moe_align_block_size` handles expert routing.

Tested with Kimi K3.1-Pro on NVIDIA CMP 170HX using gated MoE and split-expert compressed-tensors MXFP4 checkpoints. This is experimental research code tied to a specific SGLang fork rather than a patch for arbitrary upstream versions.

## Contents

- `alpha_w4a8_moe.py`: weight preparation, activation quantization, Gluon GEMM, and MoE;
- `patches/0001-alpha-w4a8-moe.patch`: the kernel and `ALPHA_W4A8=1` integration into `CompressedTensorsW4A16Mxfp4MoE`;
- `bench/bench_w4a8_moe.py`: comparison against an FP32 reference and the production Marlin W4A16 kernel, edge-case checks, and speed measurements.

The root-level kernel is byte-for-byte identical to the file installed by the patch. The copy makes it easy to read and benchmark independently.

## Requirements

- NVIDIA Ampere, compute capability 8.0; the code uses architecture-specific Gluon APIs and PTX;
- CUDA, PyTorch, and Triton with `triton.experimental.gluon.language.nvidia.ampere`;
- the SGLang fork at base commit `916bb51bf01f867211e34787f70e1ec921eb3687` (`alpha-k31-kda-lane`);
- a SGLang/Marlin JIT environment with `ninja` and `nvcc` for the benchmark.

Gluon places unpacked INT8 weights directly in the MMA operand layout. A Triton version from another environment must be checked for these APIs before use.

## Install into the Fork

```bash
git -C /path/to/sglang checkout 916bb51bf01f867211e34787f70e1ec921eb3687
git -C /path/to/sglang switch -c w4a8-moe
git -C /path/to/sglang am /path/to/w4a8-int8/patches/0001-alpha-w4a8-moe.patch
```

After building the fork environment, enable the backend alongside the existing `--moe-runner-backend marlin` option:

```bash
export ALPHA_W4A8=1
```

The Marlin setting retains the original runner as a fallback. With `ALPHA_W4A8=1`, each layer prepares W4A8 weights and `apply_weights` calls the INT8 kernel. Without the variable, the original Marlin path is used.

`SGLANG_ALPHA_OFFLOAD` is unsupported with W4A8 because this kernel only processes GPU-resident experts. For this combination, the integration patch stops loading with a clear error instead of silently skipping the host-resident tail.

Tested with K3.1 gated MoE shapes `H = routed_expert_hidden_size = 3584` and `I = 3072`. K for both GEMMs and the intermediate size must be divisible by 128. In the automatic tile table, `2 × I` and H must be divisible by BN = 128; for T > 4096, H must also be divisible by BN = 256. Column loads beyond N are not masked. Other models require shape checks, compatible `cfg`/`cfg2` tiles, and numerical validation.

## Benchmark

The benchmark runs on one GPU and does not need a live model server:

```bash
CUDA_VISIBLE_DEVICES=0 SGLANG_JIT_CACHE_DIR=/tmp/sglang-jit \
  /path/to/venv/bin/python -I bench/bench_w4a8_moe.py \
  --T 16,128,512,2048,4096 --out results.json
```

By default, it generates random MXFP4 weights with `E=360`, `topk=8`, `H=3584`, and `I=3072`. `--tune` sweeps a shared tile configuration for both GEMMs; the production kernel table was tuned separately for each GEMM. Consider the weight memory footprint and select a free GPU. The benchmark checks Marlin and W4A8 accuracy against FP32 and compares W4A8 with a reference using the same fake-quantized activations. It is not an end-to-end model-quality evaluation.

## Results

CMP 170HX, E=360/top-8, H=3584, I=3072. Timing includes both GEMMs, activation, quantization, and the expert sum (10 iterations after 3 warm-up iterations in the benchmark). Recorded on November 15, 2026; **only the MoE layer is measured**:

| Tokens per chunk | 16 | 64 | 128 | 512 | 1024 | 2048 | 4096 | 8192 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Marlin W4A16, ms | 1.68 | 4.27 | 5.41 | 5.76 | 8.11 | 13.0 | 25.7 | 42.8 |
| W4A8 Gluon, ms | 1.62 | 4.03 | 5.12 | 5.02 | 6.06 | 8.18 | 14.6 | 28.9 |
| Speedup | 1.04× | 1.06× | 1.06× | 1.15× | 1.34× | **1.59×** | **1.77×** | 1.48× |

Power-limit throttling produced up to ±10% variation between runs on this GPU. The main benefit is in prefill; decode with T≤128 shows only a small improvement. A separate check on December 11, 2026 measured 8.12 ms versus 12.87 ms for Marlin at T=2048 (1.58×), with a 0.235% relative error against the reference using the same INT8 activation quantization.

## Numerical Behavior and Limitations

E2M1 codes in an MXFP4 row can be represented exactly as INT8 values with a shared power-of-two scale when the span of block-level E8M0 exponents does not exceed 3. A scan of K3.1-p80 (23 layers × 24 experts, 5.4 million rows) found that 100% of rows satisfy this condition. For wider spans, `alpha_w4a8_prepare` coarsens the affected blocks to a common exponent and logs their count.

Exact conversion applies only to **weights**. Activations are approximate INT8 values in groups of 128 channels, and outputs and intermediate activations are rounded to BF16. Model-wide quality therefore requires a separate evaluation on the target tasks.

Other limitations of this version:

- Weight quantization and tile preparation run once after loading; block multipliers and row scales use additional GPU memory.
- The kernel is coupled to the `moe_align_block_size` API and the split-expert compressed-tensors layout. A standalone `.py` can prepare and dequantize weights without SGLang, but a full MoE invocation requires it.
- Tiles are tuned for CMP 170HX and K3.1; there is no runtime autotuning for other GPUs.
- PP, EAGLE, and KDA cluster features are outside this package; end-to-end request latency requires separate measurement.

## References and License

The algorithm follows the official paper **[Integer-Exact Microscaling: Accurate 4-Bit Weight Formats for INT8 Matrix Units](https://arxiv.org/abs/2611.00486)** by Shinyoung Kang, Junhyung Ahn, Yujun Kim, Jungho Park, and Andrew Jamieson, arXiv:2611.00486. The [authors' repository](https://github.com/shinyoungkang1/mxfp4-int8-m5) publishes W4A8 kernels for Apple M5/Metal/MLX. This project is a separate implementation for NVIDIA Ampere/SM80 using Gluon, MoE routing, and SGLang integration.

Licensed under [Apache-2.0](LICENSE), matching SGLang. The integration file in the patch is adapted from vLLM/SGLang; its SPDX and copyright notices are retained.
