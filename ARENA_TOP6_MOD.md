# Strata `q4_lite` Top-6 + 3-Tier Arena Routing Mod

> Fork / patch on top of upstream [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (preserving upstream license and attribution).

## Report Header (L5)

- **Date**: 2026-12-07
- **Device & Driver**: Windows 11 x64 / AMD Ryzen 9 7945HX (16C32T, Zen 4 AVX-512) / 32 GB DDR5-5600 / NVIDIA RTX 4060 Laptop GPU (8 GB VRAM, Driver 621.40)
- **Tool & Version**: Strata `0.1.75.2` (custom CUDA `12.9.86` `sm_89` + MSVC `19.44` `/arch:AVX512` build)
- **Sample Size**: `n = 1` single observation per configuration (256-token & 1,024-token deterministic `temperature = 0` runs)
- **Measured vs Extrapolated**: All `tok/s` and expert hit counts below are directly measured; memory savings from future expert pruning are tagged `[EXTRAPOLATED]`.
- **Conclusion Strength**: Exploratory single-machine benchmark on `Qwen4-35B-A3B-UD-IQ4_XS` (`40 layers x 256 experts`).

## What Changed (7 Surgical Files)

1. **`engine/include/strata/core/geometries/q4_lite.hpp`**: Set `g.n_expert_used = 6` (aligning trunk, prefill, verify, MoE combine, and MTP draft layer to Top-6).
2. **`engine/src/kernels/cuda/native_router.cu`**: Extended `native_router_topk_supported`, `native_router_topk`, and `native_router_topk_logits` to instantiate `<256, 6>` alongside `<256, 8>`.
3. **`engine/include/strata/core/family_layout.hpp` & `engine/include/strata/artifact/gguf_reader.hpp`**: Clamped GGUF `expert_used_count` (`8`) to `kCompiledGeometry.n_expert_used` (`6`) so unmodified Qwen4 GGUF files load without re-exporting.
4. **`engine/include/strata/kernels/route_prior.hpp`, `engine/src/kernels/cuda/route_prior.cu`, `engine/src/core/verify.cpp`**:
   - Generalized `route_prior_k_tpl<NE, KU>` to support `256 x 8` and `256 x 6` in addition to `512 x 10`.
   - Added 3-tier **Backbone-Protect + Workhorse-Arena + Fringe-Trim** routing inside one warp-level CUDA kernel:
     - `STRATA_BACKBONE_PROTECT=B` (default `0`): Top-`B` ranks are chosen strictly by unbiased router logits (protecting core semantic backbone).
     - `STRATA_BACKBONE_SPLIT_LAYER=L` (default `999`): Layers `< L` keep full `B` backbone protection while deeper redundant layers `>= L` relax to Top-1 backbone protection.
     - `STRATA_ROUTE_PRIOR=lambda` (default `0.0`): Remaining ranks give VRAM-resident experts a `+lambda` selection bonus (cache-conditional routing, arXiv:2412.00099); non-resident specialists still enter Top-6 on-demand whenever their unbiased logit beats resident candidates by `> lambda`. Weights remain unbiased Softmax re-normalized over the picked experts.
     - `STRATA_FRINGE_DROP_TAU=tau` (default `0.0`): Non-resident tail ranks (`>= B`) with normalized weight `< tau` are folded into `id[0]` with `w = 0.0` and remaining weights re-normalized, avoiding slow CPU/PCIe cold fetches.

## Build (Windows, CUDA 12.9, RTX 4060 `sm_89` + Zen 4 AVX-512)

```powershell
cmake -S engine -B build-q4-k6-sm89 -G Ninja `
  -DCMAKE_BUILD_TYPE=Release `
  -DSTRATA_ENABLE_CUDA=ON `
  -DSTRATA_GEOMETRY=q4_lite `
  -DCMAKE_CUDA_ARCHITECTURES=89 `
  -DSTRATA_PORTABLE=OFF

cmake --build build-q4-k6-sm89 --target strata -j 16
```

## Measured Results (`Qwen4-35B-A3B-UD-IQ4_XS`, 128K + `--kv-grow` + `--lookup-chain 2`, `n = 1` single observation)

| Config | CPU Distinct Experts / Layer | PCIe Experts / Layer | Decode Speed | Delta vs Stock |
| :--- | ---: | ---: | ---: | ---: |
| Stock `Top-8` (`strata 0.1.75.1`) | `7.16` | `2.04` | `56.90 tok/s` | Baseline |
| Custom `Top-6` (`sm_89 + AVX-512`, `Prior=0`) | `5.04` | `1.27` | `61.91 tok/s` | `+8.8%` |
| Custom `Top-6` + `Prior=0.5` | `2.82` | `0.60` | `71.07 tok/s` | `+24.9%` |
| Custom `Top-6` + `BB=2, Prior=1.2, Tau=0.08` (256-tok Python) | `1.45–1.82` | `0.21–0.28` | `80.49 tok/s` | `+41.5%` |
| Custom `Top-6` + `BB=2, Prior=1.2, Tau=0.08` (1,024-tok Vue 3) | `1.72` | `0.26` | `83.77 tok/s` | `+47.2%` |
| Custom `Top-6` + `BB=2/SplitL20, Prior=1.2, Tau=0.08` + CN/EN 64K 4-bit MTP Head (1,024-tok Vue 3) | `1.17` | `0.22` | `114.05 tok/s` | `+100.4%` |

## Three Claims Most Likely to Be Overturned (L8 External Review)

1. **Single-observation speedups (`n = 1`)**: Sustained multi-turn benchmarks across diverse domains (long reasoning, math proofs, multilingual prose) may show lower net speedup or higher variance than the 256-token Python and 1,024-token Vue 3 runs above.
2. **Quality impact of `Top-6` + `Prior = 1.2`**: While coding and strict JSON passed cleanly, `no-think` trick riddles showed a minor headline slip before self-correcting; complex multi-step math or obscure factual recall may degrade compared to stock `Top-8`.
3. **Hardware specificity**: Speedups rely on an 8 GB VRAM bottleneck (`~5.7%` resident experts) paired with DDR5 CPU offload; GPUs with 24 GB+ VRAM where most experts already fit in VRAM will see little or negative gain from `STRATA_ROUTE_PRIOR`.
