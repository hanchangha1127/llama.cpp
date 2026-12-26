# Muse Glimmer 1.5 FFN 1.58-bit branch

Branch: muse-glimmer-ffn-1.58bit (forked from llama.cpp 80d05b1).

This branch adds a dedicated ternary type for the Muse Glimmer 1.5 GGUF files whose
language-model FFN weights were quantized to {-1, 0, +1} and packed as base-3:

- GGML type: GGML_TYPE_TQ1_58 = 144 (tq1_58)
- block size: 256 weights, 53 bytes per block
- block layout: qs[51] little-endian base-3 integer (value = sum(code[i] * 3^i),
  code = 0,1,2 -> -1,0,+1) followed by a fp16 scale
- tensor shape: logical [K, N] (same as the other LLM weight tensors)
- payload: 1.59375 bits/weight for trits, 1.65625 bits/weight including the fp16 scale
- KV cache type: GGML_TYPE_FP4 = 145 (fp4), E2M1 values with a FP16 scale per 64-value block, 34 bytes per block (4.25 bits/weight)

## Implemented backends

- CPU: dequantize_row_tq1_58, quantize_row_tq1_58_ref, and a shared TQ1_0
  shadow cache. Contiguous 2D/3D/4D `TQ1_58` `MUL_MAT` tensors and active
  `MUL_MAT_ID` expert slices allocate one contiguous `TQ1_0` shadow range per
  tensor (54-byte blocks, about 4.4 GB extra RAM for the pure model), populated
  lazily per row, and rows are resolved through a thread-local range cache
  without per-row hash lookups or signature checks. `ggml_cpu_tq1_58_prepare_range()`
  uses a lock-free reader fast path that checks full containment and row
  alignment (reusing existing ranges for exact matches and aligned sub-views
  without stop-the-world stalls, while evicting overlapping/growing ranges
  under writer drain and bumping `g_tq1_58_cache_gen`), and all shared range
  list pointers use acquire/release atomics (`tq1_58_atomic32_cas()` returns
  the observed value directly without a racy re-load). Non-contiguous and
  direct row callers use the pointer+signature row cache. Both paths use 128
  cache-line-padded (64B) distributed reader counters with a writer-drain
  invalidation protocol, with reader depth amortized per matmul chunk.
  `ggml_backend_buffer_free()` invalidates matching ranges for all host buffers
  (including `mmap`/`from_ptr` and pinned host buffers) using interval-overlap
  checks alongside set/clear/copy hooks. Row conversion decodes 16 trits
  through four 81-entry lookup digits instead of per-trit div/mod loops. On
  AVX-512 CPUs, `ggml_vec_dot_tq1_0_q8_K` processes 4 blocks at a time
  (AVX-512 VBMI+VNNI: full 64B `qs1`/`qh` vectors with 4× fewer LUT loads per
  block, falling back to 2-block tail and AVX2), `ggml_vec_dot_q4_1_q8_1`
  processes 2 blocks per 512-bit VNNI vector (4-block unrolled with 2 FMA
  accumulators, accelerating the 53%–64% Q4_1 weights in both Pure and Hybrid),
  and `ggml_vec_dot_fp4_q8_0` decodes all 64 FP4 weights in a single AVX-512BW
  (+VNNI) pass. The original `ggml_vec_dot_tq1_58_q8_0` LUT path remains
  available for direct q8_0 callers. The eighth pass adds AVX-512/AVX2
  `quantize_row_q8_K` and AVX-512 `quantize_row_q8_1` (with exact signed-max
  tie order matching the reference), F16C `q4_1` scale loads, parallel range
  shadow fill, reader-pinned range pointers during `llamafile_sgemm`, and
  AVX-512 VBMI+VNNI `Q4_1 x Q8_1` / `TQ1_0 x Q8_K` SGEMM kernels.
- CUDA/HIP (shared ggml-cuda sources): dedicated single-block-per-thread
  `dequantize_block_tq1_58` and early-exit multiply-high `dequantize_tq1_58`
  for the conversion/cuBLAS path, multiply-high `vec_dot_tq1_58_q8_1`, and lazy
  device-side shadows. On RDNA3.5/RDNA4_M, MMQ, fused gate/up MMQ, and
  single-token decode all use one 58-byte base-81 shadow per tensor (64
  seven-bit codes + fp16 scale), with `k_tq1_b81_lut[81]` in device `.rodata`
  reused across batch/multi-token `vec_dot_tq1_b81_q8_1_generic` as well as
  single-token decode. Non-contiguous `TQ1_58` inputs bypass the shadow MMQ and
  fusion paths safely instead of aborting, `ggml_cuda_try_fuse_mul_mat_pair()`
  checks `F32`/`BF16` types, contiguity, `ne[2..3] == 1`, and `RDNA4_M`, and
  device shadow caches are invalidated via buffer lifecycle hooks (without
  unsafe whole-device clears on sibling backend free). Other architectures keep
  the 66-byte TQ2_0 shadow for TQ1_58 MMQ and decode. The GGUF file itself
  remains TQ1_58. The eighth pass adds multi-warp 2-row B81/Q4_1 MMVQ kernels,
  a GLU -> Q8_1 scratch epilogue, a 4-projection Q4_1 `2+2` launch, the
  5-node post-norm + add + pre-norm dual-output kernel, direct RoPE -> FP4
  SET_ROWS fusion, B81 scale-load distribution, and opt-in in-place shadow
  replacement (`GGML_CUDA_TQ1_REPLACE_SHADOW=1`).
- RDNA3.5/RDNA4_M shadow memory: before this pass the pure model allocated a
  per-tensor TQ2_0 MMQ shadow (~5.34 GB), a paired base-81 gate/up decode
  shadow (~3.13 GB), and a single base-81 down shadow (~1.57 GB), about 10.0 GB
  total. Sharing the per-tensor base-81 shadow across MMQ and decode removes
  the TQ2_0 and paired shadows, leaving about 4.70 GB (saving about 5.3 GB for
  the pure model; the hybrid gate/up weights drop from about 6.7 GB to 3.1 GB).
  The B81 MMQ loader reads one 32-bit window per thread via `memcpy` (single
  32-bit global load) for its four codes and uses a global L1-cached LUT
  instead of divergent constant-memory lookups, and the B81 MMVQ decode helpers
  extract seven-bit codes with pure 32-bit `lo`/`hi` bitfields instead of
  64-bit shifts.
- RDNA3.5 MMQ: added TQ1_0 and TQ2_0 MMQ tile configs for gfx1150-gfx1153 and
  RDNA4_M, and routes TQ1_58 and TQ1_0 through the base-81 MMQ path for prompt
  processing (other architectures keep the TQ2_0 MMQ path).
  This avoids expanding the FFN weights to F16 for hipBLAS. The WMMA path keeps
  I = 16 * nwarps (64 rows for 128 threads, 128 rows for 256 threads); the
  TQ2_0 J=16/32/64/128 configs and the Q4_1 J=48..128 configs use the
  128-thread/I=64 tile after measurement.
- RDNA3.5 MMQ Stream-K: the fallback-free TQ2_0 and Q4_1 J=16..128 configs use
  Stream-K and an occupancy target of 3. RDNA3.5 is included in the multi-block
  CU path so Stream-K launches nsm * occupancy blocks (120 on gfx1151) instead
  of one block per CU. This balances the smaller attention and FFN-down tiles
  across the CUs while keeping the fused FFN gate/up tiles on the tiled path.
- RDNA3.5 MMVQ: single-token Q4_1 uses VDR=4 and two output rows per block;
  paired dot-product helpers share activation loads across the two rows.
  TQ1_0 keeps two rows per block, while the TQ2_0 shadow uses one row on this
  part after measurement (two-row TQ2_0 helpers are available for other archs).
  On RDNA3.5 and RDNA4_M, TQ1_0 FFN weights use the shared base-81 shadow for
  MMQ prompt processing, the fused gate/up/GLU path, and the dedicated
  single-token gate/up and single-output kernels, so upstream-style TQ1_0
  models get the same fast paths. Other architectures keep the native TQ1_0
  kernels.
- RDNA3.5 single-token Q4_1 single-output MMVQ: a dedicated kernel
  (mul_mat_vec_q_q4_1_1out) handles the O projection, LM head, and the
  last-layer attention gate with one warp per output row on RDNA3.5/RDNA4_M
  (with explicit F32/BF16 src1/dst checks), mirroring the paired Q/gate kernel.
  The generic two-row helper remains in use for other architectures, Q4_1 paths,
  and batch sizes. Similarly, the B81 single-token TQ1 decode fast path is
  gated to RDNA3.5/RDNA4_M so other architectures do not allocate duplicate
  TQ2_0 and B81 shadows.
- K/V projection fusion: the Muse Glimmer graph expands the raw Q/K/V
  projections before their norms, RoPE, and KV-cache rotation, and the Q4_1
  pair fusion skips the view/reshape nodes between them. K and V then share one
  paired MMVQ launch with one activation quantization per layer. Greedy text
  output matches the unfused path.
- Compact base-81 shadow: single-token MMVQ and (on RDNA3.5/RDNA4_M) MMQ read
  the same 58-byte shadow block (56 bytes of 64 seven-bit base-81 codes plus
  the FP16 scale). Each lane decodes eight codes with a shared 81-entry LUT and
  dp4a; the gate/up kernel reads the separate per-tensor gate and up shadows
  with one q8_1 load, so no interleaved pair shadow is needed. The two 32-bit
  load helper replaces the previous seven-byte loop. Greedy 16-token output
  matched the TQ2_0 build, and test-backend-ops passed 13/13 TQ1_58 and 16/16
  TQ1_0 MUL_MAT cases.
- Attention Q/gate fusion: the Muse Glimmer graph places the gate projection
  next to Q for all layers except the last, and a dedicated RDNA3.5 MMVQ kernel
  computes both Q4_1 projections in one launch with one q8_1 activation load.
  The text outputs match the unfused path. Because Q4_1 is already bandwidth
  bound, the TG effect is small; the fusion removes one kernel launch and one
  activation quantization per layer.
- FFN MMQ fusion: TQ2_0 is enabled in the AMD WMMA MMQ gate/up/GLU fusion path,
  which avoids two separate FFN gate/up launches and fuses the GLU epilogue.
- Small-kernel fusion: the final logit scale is folded into the existing
  SCALE -> TANH -> SCALE softcap fusion. The existing RMS norm/scale/residual,
  RoPE/cache, and sigmoid/multiply fusions remain active.
- Muse Glimmer integrated GGUF: the LLM loader accepts the extra v.* / mm.*
  vision tensors in the same file (partial tensor load).
- Vulkan native TQ1_58, lazy TQ1_0 shadow cache, and FP4 KV cache: added
  `block_tq1_58` helpers and exact 32-bit multiply-high base-3/base-81 decoding
  in `types.glsl`, a dedicated `dequant_tq1_58.comp` (1 thread per 256-weight
  block), generic dequant/get-rows support, a flattened `(nrow, ib)`
  `mul_mat_vec_tq1_58.comp` kernel (`NUM_ROWS = 8` for single-token decode),
  and a full-block 16-chunk shared-memory cache in `mul_mm.comp`
  (`MmTypeA == GGML_TYPE_TQ1_58`). For contiguous Vulkan device-buffer `TQ1_58`
  tensors, `ggml-vulkan` lazily repacks `TQ1_58 -> TQ1_0` once on GPU via
  `tq1_58_to_tq1_0.comp` (54B/block, ~4.37 GB Pure / ~2.91 GB Hybrid,
  automatically invalidated on buffer free/clear/write/copy and device destroy,
  with graceful OOM fallback and `GGML_VK_TQ1_58_NO_SHADOW=1` opt-out). Prompt
  processing uses integer cooperative-matrix `TQ1_0` kernels (`mul_mmq_cm1` for
  both `MUL_MAT` [128-element fused half-block] and `MUL_MAT_ID` [64-element
  fused quarter-block] via `block_a_tq1_tile`, sequential `*3` SWAR unpacking
  `tq1_0_unpack4_i8`, and shared `buf_a_d[BM]` scales) with non-coopmat
  `mul_mmq.comp` `TQ1_0 × Q8_1` fallback for GPUs without cooperative matrix,
  while decode adds a single-pass `TQ1_0 × Q8_1` matvec
  (`mul_mat_vec_tq1_0_q8_1.comp`, default on RDNA3/RDNA4 too), a fused dense
  `Gate + Up + GLU` single-pass kernel (`mul_mat_vec_tq1_0_q8_1_glu.comp`), and
  a direct `RMS_NORM + MUL + ROPE + SET_ROWS(FP4)` variant. Native `GGML_TYPE_FP4` KV cache
  support is also implemented in Vulkan (`SET_ROWS`, `CPY` with IEEE-754 RTE
  FP32->FP16 scale rounding matching CPU, `dequant_fp4_transpose`, and
  `FLASH_ATTN_EXT` scalar/coopmat1/coopmat2). Verified Radeon 8060S runs on a
  shared machine (`-t 1 -fa on -ctk fp4 -ctv fp4`, 3 reps) measure Pure FP4 KV
  PP128 = 360.34 +/- 4.58 t/s, PP512 = 410.18 +/- 8.98 t/s, TG64 = 21.19 +/-
  0.09 t/s, and Hybrid FP4 KV PP128 = 380.21 +/- 5.46 t/s, PP512 = 397.31 +/-
  8.63 t/s, TG64 = 17.24 +/- 0.21 t/s (eighth-pass build; the single-pass
  shader measured 21.19 t/s vs 20.80 t/s for the LUT path, and disabling
  fusion measured 19.69 t/s Pure TG64). Earlier exclusive-resource F16 KV runs
  measured Pure PP512 = 389.46 +/- 9.99 t/s, TG32 = 20.33 +/- 0.25 t/s,
  TG64 = 20.37 +/- 0.06 t/s (matching the optimized `TQ1_0` repack at 20.48 t/s);
  `GGML_VK_TQ1_58_NO_SHADOW=1` selects native TQ1_58 shaders (9.16 t/s TG64).
  All 18/18 `MUL_MAT` tq1_58 (shadow ON and
  `NO_SHADOW=1`), 16/16 `MUL_MAT` tq1_0 (34/34 combined), 16/16 `MUL_MAT_ID`
  tq1_58/tq1_0, 8/8 `GET_ROWS` tq1_58, 8/8 `SET_ROWS` fp4, 5/5 `CPY` fp4, and
  25/25 `FLASH_ATTN_EXT` fp4 tests pass, with Pure and Hybrid F16 KV greedy
  outputs matching ROCm0 token-for-token and 4-chunk WikiText-2 PPL matching
  within error (20.28 +/- 1.80 vs 20.07 +/- 1.77).
- Metal native TQ1_58: added `dequantize_tq1_58` plus multiply-high base-3
  helpers in `dequantize.h`, `kernel_mul_mv_tq1_58_f32` (32-lane full-block
  SIMD stride with row bounds checks and MUL_MAT_ID template),
  `kernel_mul_mm_tq1_58_*` / tensor variants, and host pipeline selection. These
  kernels compile against the shared block definitions but were not
  hardware-tested in this Windows environment.
- GGUF tooling: gguf-py knows the TQ1_58 file types, implements TQ1_58 and FP4
  quantization matching the C reference, and llama-quantize accepts TQ1_58 and
  TQ1_58_HYBRID. The CUDA/HIP GET_ROWS path supports TQ1_58, and the CPU FP4
  dot product matches the E2M1 layout used by the GPU kernels.

## Build (Windows, AMD Radeon 8060S / gfx1151, ROCm SDK 7.15)

The local ROCm Python SDK is used as the HIP toolkit. The build needs the
ROCm clang/clang++ and hipcc, HIP_DEVICE_LIB_PATH, and the VS 18
developer environment:

    call "C:\Program Files\Microsoft Visual Studio\18\Insiders\VC\Auxiliary\Build\vcvars64.bat"
    set ROCM_PATH=C:\Users\asus\AppData\Local\Programs\Python\Python312\Lib\site-packages\_rocm_sdk_devel
    set HIP_PATH=%ROCM_PATH%
    set HIP_DEVICE_LIB_PATH=%ROCM_PATH%\lib\llvm\amdgcn\bitcode
    set PATH=C:\Users\asus\.local\bin;%ROCM_PATH%\bin;%ROCM_PATH%\lib\llvm\bin;%PATH%
    cmake -S . -B build-hip -G Ninja -DGGML_HIP=ON -DGPU_TARGETS=gfx1151 ^
      -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ ^
      -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=ON ^
      -DLLAMA_BUILD_SERVER=OFF -DGGML_NATIVE=ON
    cmake --build build-hip --target llama-completion llama-mtmd-cli -j 16

Note: with ROCm SDK 7.15 + MSVC 14.52, isgreater/isless/isunordered
overloads in __clang_cuda_math_forward_declares.h and __clang_hip_cmath.h
conflict with the newer MSVC <cmath>. The local SDK headers were guarded with
#if !defined(_MSC_VER) for those overloads.

## Run (GPU)

Text-only GGUF, GPU offload all layers:

    build-hip\bin\llama-completion.exe ^
      -m Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit.gguf ^
      -no-cnv -p "The capital of France is" -n 4 ^
      -c 512 -t 8 -ngl 99 --fit off

4-bit KV cache on GPU (Q4_0 and FP4 are compiled into the HIP FlashAttention
instances; use -fa on):

    build-hip\bin\llama-completion.exe ^
      -m Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit.gguf ^
      -no-cnv -p "Hello" -n 4 -c 512 -t 8 -ngl 99 --fit off ^
      -ctk q4_0 -ctv q4_0 -fa on

Dedicated FP4 KV cache on GPU (E2M1 values with a FP16 scale per 64 values):

    build-hip\bin\llama-completion.exe ^
      -m Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit.gguf ^
      -no-cnv -p "Hello" -n 4 -c 512 -t 8 -ngl 99 --fit off ^
      -ctk fp4 -ctv fp4 -fa on

Integrated vision GGUF (single file used as both model and projector):

    build-hip\bin\llama-mtmd-cli.exe ^
      -m Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-VL.gguf ^
      --mmproj Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-VL.gguf ^
      --image test.png -p "Describe the image." -n 16 ^
      -c 512 -t 8 -ngl 99 --fit off --jinja

--jinja is required for the Muse Glimmer chat template in llama-mtmd-cli.
A separate official-compatible mmproj GGUF also works with the text-only model.

## Measured on this machine

AMD Ryzen AI Max+ 395 / Radeon 8060S (gfx1151), 8 CPU threads, -ngl 99,
all 53/53 layers on ROCm0 (llama-bench; PP/TG 5 repetitions, KV tests 3):

- default F16 KV: pp128 = 352.80 +- 11.09 t/s, tg64 = 21.68 +- 0.33 t/s
- Q4_0 4-bit KV + FlashAttention: pp128 = 345.29 +- 5.42 t/s, tg64 = 21.53 +- 0.19 t/s
- short-prompt reference (default KV): pp16 = 180.37 +- 0.69 t/s, pp64 = 297.00 +- 1.42 t/s
- CPU direct ternary-state LUT (32 threads): about 1.84 s/token (0.54 tok/s)
- CPU dequantizing path before the LUT change: about 2.0 s/token

The previous commit measured pp128 = 339.31 +- 14.38 t/s and tg64 = 21.78 +- 0.10 t/s.
The initial TQ1_58 GPU build measured pp128 = 151.39 +- 1.67 t/s and tg64 = 19.86 +- 0.03 t/s.
The prompt-processing gain comes from keeping the ternary FFN in the MMQ kernel
using the faster TQ2_0 shadow layout, and enabling the fused TQ2_0 gate/up/GLU
MMQ path. The decode gain comes from the paired two-row MMVQ dot products and
the VDR=4 Q4_1 path. The Q/gate and softcap fusions reduce launches but have a
small effect on decode because Q4_1 weight bandwidth dominates.

### Base-81 MMQ integration, CPU cache cleanup, and Vulkan TQ1_58

Measured on the same Radeon 8060S, 8 threads, -ngl 99, FP4 KV + FlashAttention,
pure text GGUF, short context (-p 128 -n 64 -r 2):

- Previous release (TQ2_0 MMQ shadow + separate base-81 decode shadows):
  pp128 = 358.29 +/- 2.04 t/s, tg64 = 22.57 +/- 0.26 t/s, about 10.0 GB of
  lazy shadow buffers.
- Integrated base-81 MMQ release: pp128 = 361.88 +/- 9.60 t/s,
  tg64 = 23.23 +/- 0.09 t/s, about 4.7 GB of lazy shadow buffers. Prompt
  processing and decode are neutral within run-to-run variance (one earlier
  run showed +2.9% TG; a later run while the machine was shared with other
  workloads measured 12.58 vs 12.86 t/s TG and 125.05 vs 141.09 t/s PP, so
  absolute numbers are resource-load dependent). Shadow memory drops by about
  5.3 GB deterministically.
- CPU fallback on 32 threads: 2.98 +/- 0.02 t/s before the cache/invalidation
  work, 3.47 +/- 0.14 t/s after the distributed reader-counter fixes, and
  4.59 +/- 0.02 t/s TG64 with the contiguous range cache, lock-free
  `prepare_range` reader fast path, 4-block AVX-512 VBMI+VNNI `TQ1_0` dot,
  AVX-512 `Q4_1` VNNI, and single-pass AVX-512 `FP4` dot (within run-to-run
  variance of 4.63 +/- 0.07 t/s; TQ1_0 repack measured 4.72 +/- 0.03 t/s).
  Pure `pp128` on CPU measures 120.37 +/- 8.00 t/s.
- Vulkan TQ1_58 (lazy GPU `TQ1_0` shadow + `mul_mmq_cm1` integer coopmat PP
  with fused 128-element half-block prefetch & SWAR unpack + non-coopmat
  `mul_mmq.comp` fallback + LUT-accelerated `mul_mat_vec_tq1_0.comp` with
  `NUM_ROWS = 4` for RDNA3/RDNA4 single-token decode + integer `TQ1_0 x Q8_1`
  `mul_mat_vecq` for batched/other paths + native Vulkan FP4 KV): shared-machine
  Radeon 8060S measurements (`-t 1 -fa on -ctk fp4 -ctv fp4`, 3 reps):
  Pure FP4 KV PP128 = 362.95 +/- 2.31 t/s, PP512 = 406.97 +/- 4.78 t/s,
  TG64 = 19.82 +/- 0.06 t/s; Hybrid FP4 KV PP128 = 369.71 +/- 3.94 t/s,
  PP512 = 392.28 +/- 15.65 t/s, TG64 = 16.62 +/- 0.10 t/s. The integer
  `TQ1_0 x Q8_1` single-token path measured 15.50 t/s on Pure vs 19.82 t/s for
  the LUT FP path, so RDNA3/RDNA4 single-token decode keeps the LUT path.
  Setting `GGML_VK_TQ1_58_NO_SHADOW=1` falls back to the direct `TQ1_58` shaders
  (9.16 t/s TG64, zero extra shadow VRAM).

The pure and hybrid F16 KV greedy outputs matched on Vulkan and ROCm0
token-for-token, and Vulkan native FP4 KV produced coherent output.
`test-backend-ops` passed 19/19 TQ1_58 `MUL_MAT` cases on ROCm0 and CPU
(including `m=70, n=1/4` and non-contiguous `k_v=768`) and 18/18 on Vulkan0
  (both shadow ON and `GGML_VK_TQ1_58_NO_SHADOW=1`), plus 16/16 `MUL_MAT` tq1_0
and 16/16 `MUL_MAT_ID` tq1_58/tq1_0 on Vulkan0, 8/8 `GET_ROWS` tq1_58
(ROCm0/Vulkan0), 8/8 `SET_ROWS` fp4, 5/5 `CPY` fp4, and 25/25 `FLASH_ATTN_EXT`
fp4 across ROCm0, CPU (now AVX2-vectorized), and Vulkan0 (alongside 16/16
TQ1_0, 51/51 TQ2_0, 102/102 Q4_1, 4740/4740 `FLASH_ATTN_EXT`, and 212/212
`SET_ROWS` on ROCm0); `test-quantize-fns` passed all CPU tests including AVX2
`ggml_vec_dot_fp4_q8_0` (`dot product error = 0.023231`), 4-row imatrix
weighting, FP4/TQ1_58 validation, scale-only/partial-row/`from_ptr`
  invalidation, a 4-thread concurrent reader/free stress test, and the
  graph-compute range-cache mutation/concurrency test.

Latest full-power ROCm0 verification (`-t 1 -b 2048 -ub 512 -ngl 99 -fa 1 -ctk fp4 -ctv fp4`,
after Pass 3 `mmq-load-tiles.cuh` 32-bit `memcpy` load, 32-bit B81 extraction, and RDNA4_M FA tile guard):
- Pure short context: pp4 = 80.08 +/- 0.55 t/s, pp128 = 393.56 +/- 7.78 t/s,
  pp512 = 423.36 +/- 5.10 t/s, tg64 = 22.45–22.89 t/s
- Pure depth 2048 (pass-1 baseline): pp128 = 326.53 +/- 33.64 t/s,
  pp512 = 373.98 +/- 11.43 t/s, tg64 = 21.70 +/- 0.18 t/s
- Hybrid short context: pp4 = 59.72–60.90 t/s, pp512 = 397.04–399.97 t/s,
  tg64 = 17.39–17.91 t/s

### Final RDNA3.5 kernel pass (Stream-K and single-output Q4_1 MMVQ)

The final pass enables Stream-K with occupancy 3 for the fallback-free TQ2_0
and Q4_1 MMQ tiles on RDNA3.5 and adds a single-output Q4_1 MMVQ kernel for the
single-token O/K/V/LM-head/last-gate projections.

Measured on the same Ryzen AI Max+ 395 / Radeon 8060S (gfx1151), 8 CPU threads,
-ngl 99, FP4 KV + FlashAttention, text-only GGUF:

- Short context (-p 128 -n 64 -r 5): pp128 = 354.16 +- 6.64 t/s and 387.72 +- 15.13 t/s
  in two final runs (PP variance is about +/-10-15 t/s), tg64 = 22.07 +- 0.13 t/s
  and 21.82 +- 0.30 t/s.
- Depth 2048 (-p 128 -n 64 -d 2048 -r 3): pp128 = 366.42 +- 5.29 t/s, tg64 = 20.99 +- 0.11 t/s.
- Alternating A/B runs on the same binary: Stream-K + occupancy 3 measured
  pp128 = 379.00/372.12 t/s vs 362.16/359.40 t/s for the previous occupancy-2
  tiled configuration (about +4% PP).
- Alternating A/B runs with and without the single-output Q4_1 kernel measured
  O projection cost 3.52 -> 3.22 ms/token and LM head cost 3.82 -> 3.68 ms/token
  (about 0.4 ms/token less in TG); end-to-end TG is within run-to-run noise.
- Verification on the final build: test-backend-ops Q4_1 102/102 and TQ2_0 51/51
  MUL_MAT tests passed; text-only FP4 KV generation produced coherent output.

### Single-token decode pass (K/V fusion and dedicated TQ2_0 MMVQ)

The decode pass fuses the K and V Q4_1 projections into one paired launch and
adds dedicated TQ2_0 MMVQ kernels for the fused FFN gate/up/GLU and FFN down
projections. The gate/up pair uses an interleaved pair shadow (gate block then
up block). All changes are in the GPU decode path; prompt processing still uses
the MMQ and TQ2_0 tile paths above.

Measured on the same Ryzen AI Max+ 395 / Radeon 8060S (gfx1151), 8 CPU threads,
-ngl 99, FP4 KV + FlashAttention, text-only pure ternary GGUF, short context
(-p 0 -n 64 -r 2, six alternating runs in both orders):

- Baseline ee35ffb: tg64 = 21.90 t/s (21.93, 21.87, 21.91).
- New build: tg64 = 22.11 t/s (22.20, 22.02, 22.10), about +1.0% TG.
- Prompt processing is unchanged within run-to-run noise (about 365-385 t/s
  for pp128); the decode changes do not alter the MMQ path.
- Hybrid GGUF short TG: baseline 17.42 t/s (17.58, 17.26, 17.42), new build
  17.49 t/s (17.59, 17.58, 17.31), about +0.4% (within noise).

The TG variance is about +/-0.2 t/s between runs, so the gain is small. The
dedicated TQ2_0 gate/up and down kernels and the K/V pair fusion were each also
checked separately with alternating A/B runs and were kept because every
comparison was neutral or positive. Verification on the final build:
test-backend-ops Q4_1 102/102, TQ2_0 51/51, FLASH_ATTN_EXT 4740/4740, and
SET_ROWS 212/212 passed; greedy 16-token output matched the baseline exactly.

### FP4 GQA tile decode pass

On RDNA3.5, single-token FP4/FP4 decode with GQA now selects the FP4 GQA tile
kernel (ncols2 = 16) instead of the vector kernel when the head size is 128 and
the GQA tile conditions hold. The FP4 tile kernel keeps 16 query heads per
block and shares the FP4 K/V loads across them, which measured faster at both
short context and depth 2048.

Alternating A/B against ee35ffb on the same machine, 8 threads, -ngl 99, FP4 KV + FlashAttention, text-only pure ternary GGUF:

- Short context (-p 0 -n 64 -r 2, balanced order): ee35ffb 22.01 t/s
  (22.09, 22.16, 21.79) vs new build 22.33 t/s (22.41, 22.32, 22.25), about
  +1.4% TG. This includes the K/V fusion and dedicated TQ2_0 MMVQ changes.
- Depth 2048 (-p 0 -n 64 -d 2048 -r 2, balanced order): ee35ffb 21.09 t/s
  (20.90, 21.27) vs new build 21.40 t/s (21.64, 21.15), about +1.5% TG.
- Prompt processing is unchanged within run-to-run noise.

The APU clock varies between runs (about +/-0.3 t/s for tg64), so the absolute
numbers should be compared only within the alternating runs. Verification on
the final build: test-backend-ops Q4_1 102/102, TQ2_0 51/51, FLASH_ATTN_EXT
4740/4740, and SET_ROWS 212/212 passed; greedy 16-token output matched the
baseline exactly.

Measured device copy bandwidth on this machine is about 209 GB/s total
(read+write), and a read-only kernel reaches about 239 GB/s, consistent with the
LPDDR5 quad-channel integrated memory. The TQ2_0 shadow makes one decode pass
read about 9 GB of weights, so the read-bandwidth ceiling is roughly 26.6 tok/s;
the remaining gap is attention/Q4_1 layer overhead and kernel efficiency.

## FP4 KV cache (GGML_TYPE_FP4)

This branch implements a dedicated FP4 KV cache type for K and V caches:

- GGML type: GGML_TYPE_FP4 = 145 (fp4)
- block size: 64 values, 34 bytes per block: 32 bytes of packed E2M1 nibbles + 2-byte FP16 scale
- E2M1 values: {0, 0.5, 1, 1.5, 2, 3, 4, 6} with sign; low nibble = element 2j, high nibble = element 2j+1
- quantization: FP16 scale = amax / 6, then nearest E2M1 code
- rate: 4.25 bits/weight, 5.6% smaller than Q4_0 (4.5 bits/weight) and 73.4% smaller than F16
- KV cache memory for Muse Glimmer 1.5: 14,144 bytes/token vs 14,976 bytes/token for Q4_0
- CLI: -ctk fp4 -ctv fp4 -fa on

Implementation:

- CPU reference: quantize_row_fp4_ref, dequantize_row_fp4, and AVX2-vectorized
  ggml_vec_dot_fp4_q8_0 (with scalar fallback for non-AVX2 builds)
- CUDA/HIP: FP4 `SET_ROWS` and `CPY` (`F32 <-> FP4`) with FP16-rounded scale
  matching CPU/gguf-py; dedicated FP4 -> F16/BF16/F32 conversion kernel;
  FP4/FP4 FlashAttention tile kernel with register-only E2M1 decoding
  (`fp4_to_half_bits_fast()`, avoiding file-scope shared memory and entry
  barriers), GQA ncols2=16 decode path, and RDNA3.5 config (256 threads,
  occupancy 4, nbatch_fa=32, nbatch_K=64); FP4/FP4 FlashAttention vector kernel
- Vulkan: native FP4 `SET_ROWS`, `CPY` (`F32 <-> FP4`, `FP4 -> FP4`) with
  IEEE-754 RTE FP32->FP16 scale rounding, `dequant_fp4_transpose`, and
  `FLASH_ATTN_EXT` scalar/coopmat1/coopmat2 kernels
- CMake: fp4-fp4 is included in the default GGML_CUDA_FA_QUANTS list

Verification:

- test-backend-ops: `SET_ROWS` fp4 8/8, `CPY` fp4 5/5, and `FLASH_ATTN_EXT`
  fp4 25/25 passed across ROCm0, CPU, and Vulkan0 (plus full ROCm0
  `FLASH_ATTN_EXT` 4740/4740 and `SET_ROWS` 212/212)
- FP4 KV sample generation (ROCm0 and Vulkan0), integrated VL GGUF, and CPU fallback path tested

Measured on this machine (same alternating-run setup as above):

- short context (-p 128 -n 64): FP4 pp128 = 359.9 t/s, tg64 = 21.28 t/s vs Q4_0
  pp128 = 360.9 t/s, tg64 = 21.15 t/s (TG +0.6%, PP within noise)
- depth 2048 (-p 128 -n 64 -d 2048): FP4 pp128 = 326.6 t/s, tg64 = 20.61 t/s vs
  Q4_0 pp128 = 326.3 t/s, tg64 = 20.26 t/s (TG +1.7%, PP within noise)
- F16 reference: short pp128 = 372.6 t/s, tg64 = 21.53 t/s; depth 2048 pp128 = 345.4 t/s,
  tg64 = 21.01 t/s (faster, but uses 3.76x the KV memory of FP4)

PP variance is about +/-10-15 t/s between runs, so the FP4 PP difference is within noise.
The FP4 cache is lossy and can slightly change greedy continuations.

## MTP / drafter
Muse Glimmer 1.5 has no built-in MTP head or nextn tensors. The separate
DFlash-2 drafter checkpoint and its local files have been removed; inference
uses the target model alone.

## QAT and hybrid variant

Naive per-group ternary PTQ gave a WikiText-2 PPL of 64.70 +/- 2.29 (32 chunks of
512 tokens, FP4 KV + FlashAttention) against 6.305 +/- 0.18 for the official
Q4_K GGUF. Two initial QAT scale passes were added using WikiText-2 tokens
collected from the official Q4_K model (the first pass used 2,048 train tokens;
v2 uses 6,144 train and 2,048 validation tokens):

- Pure ternary QAT: initialize scales with an imatrix-weighted ternary
  least-squares solution, then run 60 steps per layer of scale-only QAT with
  cosine LR, gradient clipping and 6,144 train tokens (2,048 validation tokens),
  minimizing MSE against the official Q4_K FFN output. Trits stay fixed during
  training by default and can be recomputed only when validation MSE improves;
  a layer-0 check found the recomputed trits equal to the originals. v2 PPL is
  16.93 +/- 0.51 and mean KLD vs official logits is 1.178 +/- 0.015, down from
  19.38 +/- 0.59 and 1.325 +/- 0.016 for the 30-step run.
- Hybrid QAT: keep `gate_proj` and `up_proj` ternary and fix `down_proj` to the
  exact source INT4 (GGUF Q4_1). Run 60 steps per layer of gate/up scale-only
  QAT with cosine LR, gradient clipping and validation-gated trit recomputation
  against the same target. v2 PPL is 9.25 +/- 0.27 and mean KLD is 0.503 +/- 0.009,
  down from 9.88 +/- 0.29 and 0.572 +/- 0.009 for the 40-step run; validation
  kept the original trits in every layer.

Both `qat_ffn_scales.py` and `qat_hybrid_scales.py` expose full QAT v4
capabilities (`--trit-ste`, `--post-norm-loss`, `--train-norms` [optimizing
F32 `ffn_norm.weight` while keeping `post_ffw_norm.weight` frozen to prevent
MSE shrinkage], `--auto-smooth-in` [per-layer AWQ/SmoothQuant power selection
in `{0, 0.25, 0.5}`], `--batch-size`, `--split-grad-clip`, `--best-val-every`,
`--polish-steps`, `--calib-x-dir`, comma/range `--layers`, and optional
`--src-vl`/`--out-vl`), alongside `sync_vl_ffn.py` for fast lossless text->VL
FFN/norm syncing and `qat_sequential.py`. End-to-end logit KLD distillation
(QAT v5) is implemented by `qat_e2e_kld.py`; it loads a v4 GGUF with frozen
2-bit-packed ternary trits and GPU-packed Q4_1 weights, replays the exact
52-layer Muse Glimmer graph (with gradient checkpointing and a pre-training
parity gate), and optimizes all FFN FP16 scales plus F32 residual/output norms
against `llama-calib-dump --logits-topk` Top-64 + residual-tail teacher logits.
Latent weights are initialized from
`clamp(w / alpha, -3, 3)` and updated through `_TernaryScaleBF16STE`.
Full 52-layer runs (WikiText-2 32 x 512, FP4 KV, `official_logits.kld`):
- Hybrid v2 (previous, scale-only, WikiText-2 6K): PPL `9.2544 +/- 0.2692`,
  mean KLD `0.5032 +/- 0.0091`, same top-1 `73.235%`.
- Hybrid v3 (experimental, `--trit-ste --trit-lr 1e-2`, WikiText-2 6K): PPL `9.2544 -> 9.0996 +/- 0.2658`
  (-1.67%), mean KLD `0.5032 -> 0.4812 +/- 0.0090` (-4.37%), same top-1 `73.615%`.
- Hybrid v4 (previous) (`--trit-ste`, default `--trit-lr 1e-2`, `--post-norm-loss
  --train-norms --auto-smooth-in --split-grad-clip --batch-size 2048 --steps 120
  --best-val-every 15 --polish-steps 20`, 16,384
  multi-domain train tokens with `--parse-special`): 52-layer mean `post_norm`
  `0.1557 -> 0.0778` (3.91% flips), **PPL `8.3488 +/- 0.2415`** (-9.79% vs v2;
  quantization gap vs official `6.300` cut by 30.7%), **mean KLD `0.3819 +/- 0.0077`**
  (-24.1% vs v2), median KLD `0.1649` (-31.6%), **same top-1 `76.483%`** (+3.25%p),
  RMS delta-p `19.382%`; greedy chat cleanly transitions `to=self` -> `to=user`
  where Hybrid v2 looped in `to=self`.
- **Hybrid v5 (published, E2E KLD)** (`qat_e2e_kld.py` from v4; frozen trits;
  53,993,472 FFN FP16 scales + 1,391,104 F32 norm elements; 65,536 train /
  8,192 validation unique multi-domain tokens; 64 steps; `--lr-alpha 3e-3
  --lr-norm 1e-3 --anchor-wd 0.5`): parity gate `99.61%` top-1 / self-KLD
  `0.001103`; **PPL `7.8632 +/- 0.2294`** (`-5.8%` vs v4; closes 23.7% of the
  remaining PPL gap to official `6.300`), **mean KLD `0.3096 +/- 0.0065`**
  (`-18.9%` vs v4), median KLD `0.1305`, **same top-1 `78.676%`**, RMS delta-p
  `16.969%`; 0 extra bytes and 0% inference overhead.
- Pure v2 (previous, scale-only, WikiText-2 6K): PPL `16.9254 +/- 0.5084`,
  mean KLD `1.1781 +/- 0.0154`.
- Pure v3 (experimental, `--trit-ste --trit-lr 1e-2`, WikiText-2 6K): PPL `16.9254 -> 15.8670 +/- 0.4739`
  (-6.25%), mean KLD `1.1781 -> 1.1079 +/- 0.0151` (-5.95%), same top-1 `60.809%`.
- Pure v4 (previous) (same v4 recipe as Hybrid v4): 52-layer mean `post_norm`
  `0.2837 -> 0.1491` (4.54% flips), **PPL `13.1351 +/- 0.3920`** (-22.4% vs v2;
  quantization gap vs official cut by 35.7%), **mean KLD `0.9041 +/- 0.0135`**
  (-23.3% vs v2), median KLD `0.4834`, **same top-1 `64.816%`** (+4.01%p vs v3),
  RMS delta-p `31.285%`; restores valid `to=self<|message|>` headers where Pure
  v2 broke immediately.
- **Pure v5 (published, E2E KLD)** (`qat_e2e_kld.py` from v4; frozen trits;
  80,990,208 FFN FP16 scales + 1,391,104 F32 norm elements; same 65,536 / 8,192
  token teacher set; 64 steps; `--lr-alpha 4e-3 --lr-norm 1.5e-3 --anchor-wd
  0.5`): parity gate `98.05%` top-1 / self-KLD `0.001004`; **PPL `9.6860 +/-
  0.2933`** (`-26.3%` vs v4; closes 50.5% of the remaining PPL gap to official
  `6.300`), **mean KLD `0.5464 +/- 0.0099`** (`-39.6%` vs v4), median KLD
  `0.2551`, **same top-1 `72.684%`**, RMS delta-p `23.160%`; resolves the
  greedy repetition loops seen with Pure v4 on coding prompts; 0 extra bytes
  and 0% inference overhead.
The published pure and hybrid text, VL, and compat TQ1_0 GGUFs carry the v5
weights; v2, v3, and v4 remain historical comparisons. Every TQ1_58 trit is
bit-identical between v4 and v5 (only FP16 scales and F32 norms change), and
the VL files are byte-identical to the v4 VL files outside the 365 synced
FFN/norm tensors. For an
intermediate-quality variant, `convert_ffn_down_q4_1.py --layers 0-3,48-51`
converts any comma-separated list of layer indices or ranges to Q4_1, providing
a size/quality point between the pure and hybrid files.

Reference points on the same chunks: official Q4_K with F16 KV has PPL
6.241 +/- 0.178; the v2 hybrid model with F16 KV has PPL 9.657 +/- 0.281; replacing
all FFN weights with exact source Q4_1 gives PPL 6.305 +/- 0.180. FP4 KV
therefore costs about 1% PPL on the official model and 2.3% on the hybrid model.

The pure ternary model is published at
https://huggingface.co/HCHs/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-GGUF and the
hybrid model at
https://huggingface.co/HCHs/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-Hybrid-GGUF.

## Deployment and reproducibility

### RDNA3.5 configuration sweep (exclusive resources)

The engine was re-tuned with the machine dedicated to inference (pure text
TQ1_58, FP4 KV + FlashAttention, Radeon 8060S, gfx1151):

- Runtime: `-t 1` was fastest for prompt processing (PP512 437.5 vs 420.6 t/s
  at 2 threads and 418.0 t/s at 4 threads; TG was 23.5-23.6 t/s at all three).
  `-b 2048 -ub 512` was best for PP512 (418.3 t/s vs 412.7 t/s at 256; 1024
  was within noise). FP4 KV + FA on matched F16/Q8_0/Q4_0 speed within noise
  while using less KV memory, so `-ctk fp4 -ctv fp4 -fa on` remains the default.
- MMQ B81 tile: J=128, I=64, 128 threads, occupancy 3, Stream-K remained best.
  I=128/256 threads was about 5% slower, J=64 was about 10% slower, occupancy
  1/2/4 and disabling Stream-K were neutral within run variance, and the TQ2_0
  MMQ shadow was neutral versus B81. The existing B81 configs were retained.
- FP4 GQA-16 FlashAttention tile: the existing (256 threads, occupancy 4,
  nbatch_fa 32, nbatch_K 64) config beat 256/3/64/64, 256/4/64/64 and
  256/5/32/64 by about 0.5-1% TG and was retained.
- B81 single-token decode: the existing one-warp-per-row shared-LUT kernels
  beat a 4-row block variant by about 12% TG and a direct global-LUT variant by
  about 8% TG, so the shared-LUT layout was retained.
- Hybrid model: `-t 1` gave the best PP512 (419.3 vs 410.4 t/s at 2 threads),
  while TG was similar (17.85 vs 18.14 t/s), matching the pure model choice.

The release launchers for text and server now use `-t 1 -b 2048 -ub 512`; the
VL launcher keeps `-t 8` because the vision path was not part of this sweep.

- `scripts/muse-glimmer/` contains CLI-driven versions of the base quantizer,
  TQ1_58 header upgrade, imatrix + activation calibration, pure and hybrid QAT
  scripts, metadata patcher, and Windows launcher/download scripts.
- `tools/calib-dump` dumps `ffn_norm-<layer>` inputs and `ffn_out-<layer>`
  targets for all 52 layers from the official GGUF. All token logits are
  requested so the last layer is evaluated for every token; the tool creates
  missing output directories automatically and truncates each tensor file on
  first write (preventing append corruption when reusing an output directory).
- File types `LLAMA_FTYPE_MOSTLY_TQ1_58` (144) and
  `LLAMA_FTYPE_MOSTLY_TQ1_58_HYBRID` (145) were added so GGUF metadata no longer
  reports the inherited `Q4_K - Small` label.
- Windows gfx1151 prebuilt binaries are published on the fork's GitHub
  Releases. The release includes the minimal ROCm runtime DLLs, launchers using
  `-ngl 99 --fit off -ctk fp4 -ctv fp4 -fa on`, download helpers for the TQ1_0
  repacks, and the repacker/QAT scripts under `scripts/`.
- Tests and CI: `test-quantize-fns` covers TQ1_58 roundtrip, 4-row imatrix
  weighting, FP4/TQ1_58 row validation, and CPU row-cache invalidation
  (scale-only, partial-row, `from_ptr` buffer free, 4-thread concurrent stress,
  and the graph-compute range-cache mutation/concurrency test);
  `test-backend-ops` covers 19/19 TQ1_58 `MUL_MAT` cases on CPU/ROCm0 (18/18
  on Vulkan0), 16/16 TQ1_0 `MUL_MAT` on CPU/Vulkan0, plus 8/8 `SET_ROWS` fp4,
  5/5 `CPY` fp4, and 25/25 `FLASH_ATTN_EXT` fp4 across CPU, ROCm0, and
  Vulkan0; `gguf-py/tests` (23 tests) covers TQ1_58/FP4 quantizers, layer
  parsing, lossless repacking, `sync_vl_ffn`, and `qat_sequential`.
  `.github/workflows/muse-glimmer.yml` runs the CPU tests (`test-quantize-fns`,
  `test-backend-ops` TQ1_58 + FP4, pytest) and a Vulkan shader/backend build on
  Ubuntu runners.
- Direct packed TQ1_58 MMVQ (removing the TQ2_0 shadow) was tested and reverted:
  base-3 decoding lowered TG from about 22.1 to 8.97 tok/s. A fused RoPE + FP4
  SET_ROWS kernel was also tested; it produced identical output and neutral
  end-to-end performance within run-to-run noise.

## Compatibility with TQ1_0 and upstream tooling

`scripts/muse-glimmer/repack_tq1_0.py` converts TQ1_58 tensors to the standard
TQ1_0 layout and back without changing any trit or FP16 scale. Both types use
256-weight blocks with one FP16 scale; only the byte packing differs. The script
rewrites GGUF offsets and sizes in a streaming pass, updates `general.file_type`
and the Muse Glimmer layout metadata, and verifies the trit and scale round trip
for every chunk. Other tensor types are sized with the gguf-py quantization
table, so mixed-type GGUFs repack as well, and `--jobs` parallelizes conversion
across tensor workers.

    python scripts/muse-glimmer/repack_tq1_0.py \
      --src Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit.gguf \
      --dst compat/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-TQ1_0.gguf

    python scripts/muse-glimmer/repack_tq1_0.py \
      --src compat/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-TQ1_0.gguf \
      --dst Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-TQ1_58.gguf --to tq1_58

The default direction adds one byte per 256 weights: the pure text tensor
payload grows by 80,990,208 bytes and the GGUF file grows from 8,761,160,864 to
8,842,151,040 bytes. The default `general.file_type` becomes TQ1_0 (36).
`--file-type keep`, `tq1_58` and
`tq1_58_hybrid` are also available, and `--dry-run` prints the plan without
writing.

Verification on this machine: converting the pure text GGUF took 284.5 s
sequentially, 146.1 s with `--jobs 8` in the first comparison, and 106.5 s for
the regenerated v2 file; the parallel outputs were byte-identical to the
sequential SHA-256 (`58c22c77...`) with per-chunk verification. The CPU
row-cache test also verifies that overwriting a TQ1_58 row in place refreshes
its shadow. The fork produced identical greedy 16-token output from
the TQ1_58 original and the TQ1_0 repack. The repacked file also loaded and ran
on an unmodified upstream llama.cpp build at base commit b580dc1 (CPU, text-only
model), producing the same tokens. On the fork, llama-bench tg64 with FP4 KV and
FlashAttention measured 22.50 +/- 0.07 t/s for the TQ1_58 original and
22.32 +/- 0.02 t/s for the TQ1_0 repack, so the standard layout runs at the same
speed within run-to-run variance.

The integrated VL files use the same lossless repack. All non-FFN tensors,
including the vision encoder and projector, are copied unchanged: the pure VL
file grows from 10,425,454,592 to 10,506,444,800 bytes and the hybrid VL file
from 13,314,105,344 to 13,368,098,816 bytes. Both VL TQ1_0 files were run on
the fork with `llama-mtmd-cli` and a vision prompt; the hybrid VL file produced
a coherent description. With F16 KV the hybrid VL TQ1_0 output matched the
TQ1_58 original exactly; with FP4 KV the continuation can differ because FP4 KV
is lossy and sensitive to small kernel accumulation-order differences. The
integrated VL loader is fork-specific, so the unmodified upstream check above
uses the text-only files.

Tooling notes:

- `llama-quantize` accepts `TQ1_58` (ternary gate/up/down, Q4_1 elsewhere) and
  `TQ1_58_HYBRID` (ternary gate/up, Q4_1 down and elsewhere). Without `--pure`,
  both reproduce the published tensor layout; `--pure` quantizes all eligible
  tensors to the selected type. When `--imatrix` is supplied, `quantize_tq1_58`
  applies the shared 1D per-input-channel imatrix weights across every row
  (fixing an earlier multi-row pointer offset bug) for weighted mean-absolute
  initialization and iterative refinement; output without an imatrix is
  unchanged. `ggml_validate_row_data` also validates `GGML_TYPE_FP4` scales.
  The model loader recognizes TQ1_58 when guessing a missing file type.
- gguf-py exposes `GGMLQuantizationType.FP4 = 145` and the TQ1_58 file types
  144/145. Its TQ1_58 quantizer matches the C reference byte-for-byte, and its
  FP4 quantizer/dequantizer matches the C E2M1 block layout.
- CPU FP4 `vec_dot` now maps the two Q8_0 sub-blocks to the matching half of the
  64-value FP4 block. This fixes the CPU fallback path used with `-ctk fp4
  -ctv fp4 -fa on`; test-quantize-fns FP4 dot error dropped from 1.06 to 0.023.
- The CUDA/HIP TQ1 shadow caches (TQ2_0 and base-81) are keyed by device,
  address, size and type, and entries are invalidated on `free_buffer`,
  `memset_tensor`, `set_tensor*`, `cpy_tensor*`, and `clear` with device and
  interval-overlap checks. On RDNA3.5/RDNA4_M only the shared base-81 cache is
  populated for TQ1_58/TQ1_0; other architectures keep the TQ2_0 path without
  allocating B81 decode shadows. The CPU row cache is invalidated for all host
  buffers in `ggml_backend_buffer_free()` (including `mmap`/`from_ptr`) plus
  set/clear/copy paths.
- Vulkan TQ1_58 (lazy GPU `TQ1_0` shadow via `tq1_58_to_tq1_0.comp` +
  `mul_mmq_cm1` integer coopmat `TQ1_0` PP with fused half-block prefetch +
  non-coopmat `mul_mmq.comp` fallback + LUT `mul_mat_vec_tq1_0.comp` with
  `NUM_ROWS = 4` for RDNA3/RDNA4 single-token decode + integer `TQ1_0 x Q8_1`
  `mul_mat_vecq` for batched/other paths + native FP4 KV) was verified on
  Radeon 8060S: shared-machine FP4 KV Pure PP128 362.95 / PP512 406.97 /
  TG64 19.82 t/s, Hybrid PP128 369.71 / PP512 392.28 / TG64 16.62 t/s, with
  greedy parity and 4-chunk WikiText-2 PPL parity (20.28 vs 20.07) against
  ROCm0. `GGML_VK_TQ1_58_NO_SHADOW=1` selects the zero-shadow native `TQ1_58`
  shaders (9.16 t/s TG64). The full verification suite passes: `MUL_MAT`
  `q4_1|tq1_0|tq1_58|fp4` 137/137 on ROCm0/CPU, full `MUL_MAT_ID` 1768/1768
  (ROCm0) and 1794/1794 (CPU) including 16/16 TQ1_0/TQ1_58 cases, Vulkan0
  `MUL_MAT` 34/34 and `MUL_MAT_ID` 16/16 (default and
  `GGML_VK_DISABLE_COOPMAT=1`), `NO_SHADOW=1` `MUL_MAT` 18/18, `FLASH_ATTN_EXT`
  `fp4` 25/25, `CPY`/`SET_ROWS` `fp4` 16/16 Vulkan0 (19/19 ROCm0, 97/97 CPU),
  `test-quantize-fns` 0 failed, and `gguf-py` 23/23 passed.
  Metal TQ1_58 kernels are implemented (with bounds checks and 32-lane SIMD
  decoding) but untested on this Windows system; NVIDIA CUDA
  compilation/execution also remains to be checked on hardware.

## Eighth optimization pass (2026-12-26)

This pass keeps the GGUF weights unchanged and optimizes the non-training
runtime on CPU, ROCm/HIP, and Vulkan:

- **CPU**: AVX-512/AVX2 `quantize_row_q8_K` and AVX-512 `quantize_row_q8_1`
  (including reference-compatible signed-max tie selection), F16C `q4_1`
  scale loads, parallel `TQ1_58 -> TQ1_0` range fill with reader-pinned range
  pointers, and AVX-512 VBMI+VNNI `Q4_1 x Q8_1` / `TQ1_0 x Q8_K` SGEMM
  kernels in `llamafile_sgemm`.
- **ROCm/HIP**: 4-warp x 2-row B81/Q4_1 MMVQ kernels, a GLU -> Q8_1 scratch
  epilogue, a 4-projection Q4_1 `2+2` launch, a 5-node
  post-norm + add + pre-norm dual-output kernel, direct RoPE -> FP4 SET_ROWS
  fusion, B81 scale-load distribution, and opt-in in-place shadow replacement.
  The shared-memory LDS copy of `k_tq1_b81_lut` was tested and reverted after
  it reduced PP512 from about 445 to 237 t/s; the L1-cached global LUT plus
  the new scale-row distribution is retained.
- **Vulkan**: single-pass `TQ1_0 x Q8_1` matvec (now also default for
  RDNA3/RDNA4 single-token decode), fused dense Gate + Up + GLU, a direct
  `RMS_NORM + MUL + ROPE + VIEW + SET_ROWS(FP4)` variant, and opt-in in-place
  shadow replacement. Muse Glimmer's default graph applies a Hadamard KV
  rotation between RoPE and SET_ROWS, so the existing 3-node
  `RMS_NORM + MUL + ROPE` fusion remains active there; the direct FP4 path was
  verified with `LLAMA_ATTN_ROT_DISABLE=1` (fusion ON/OFF output identical).

### Verification and measurements

| Check | Result |
| --- | --- |
| `test-quantize-fns` (HIP/CPU and Vulkan/CPU builds) | 0 failed, including the new `q8_K` signed-max tie test |
| `test-backend-ops` CPU `MUL_MAT` + `MUL_MAT_ID` (`q4_1\|tq1_0\|tq1_58\|fp4`) | 232/232 passed |
| `test-backend-ops` ROCm0 `MUL_MAT` + `MUL_MAT_ID` (`q4_1\|tq1_0\|tq1_58\|fp4`) | 232/232 passed; `GGML_CUDA_TQ1_REPLACE_SHADOW=1` 51/51 passed |
| `test-backend-ops` ROCm0 `ROPE`, `RMS_NORM`, FP4 `SET_ROWS`/`CPY`/`FLASH_ATTN_EXT` | 835/835 and 44/44 passed |
| `test-backend-ops` Vulkan0 `MUL_MAT` / `MUL_MAT_ID`, replace/no-shadow/non-coopmat | 126/126, 16/16, 50/50, 18/18, 50/50 passed; TQ1_0 `k=4096` 2/2 |
| `test-backend-ops` Vulkan0 `ROPE`, `RMS_NORM`, FP4 `SET_ROWS`/`CPY`/`FLASH_ATTN_EXT` | 855/855 and 16/16 passed |
| `gguf-py/tests` | 19 passed, 4 skipped |
| Greedy smoke, Pure/Hybrid, FP4 KV | Pure/Hybrid coherent; ROCm/Vulkan fusion ON/OFF and in-place ON/OFF outputs identical; VL red-circle prompt coherent on Pure ROCm/Vulkan and Hybrid ROCm |

Benchmarks below use `llama-bench -t 1 -fa on -ctk fp4 -ctv fp4 -b 2048 -ub 512
-p 128,512 -n 64 -r 3` (CPU uses `-ngl 0 -t 32 -p 128 -n 64 -r 3`):

| Backend / model | PP128 (t/s) | PP512 (t/s) | TG64 (t/s) |
| --- | ---: | ---: | ---: |
| Vulkan0 Pure | 360.34 +/- 4.58 | 410.18 +/- 8.98 | 21.19 +/- 0.09 |
| Vulkan0 Pure, `GGML_VK_TQ1_REPLACE_SHADOW=1` | 362.45 +/- 2.66 | 416.37 +/- 5.32 | 21.35 +/- 0.15 |
| Vulkan0 Pure, `GGML_VK_DISABLE_FUSION=1` | 358.63 +/- 3.71 | 416.66 +/- 2.06 | 19.69 +/- 0.05 |
| Vulkan0 Hybrid | 380.21 +/- 5.46 | 397.31 +/- 8.63 | 17.24 +/- 0.21 |
| ROCm0 Pure | 413.99 +/- 6.75 | 442.48 +/- 3.84 | 23.04 +/- 0.09 |
| ROCm0 Pure, `GGML_CUDA_TQ1_REPLACE_SHADOW=1` | 396.50 +/- 0.76 | 439.44 +/- 9.61 | 23.34 +/- 0.07 |
| ROCm0 Hybrid | 391.69 +/- 7.88 | 418.03 +/- 7.86 | 17.41 +/- 0.42 |
| CPU Pure (32 threads) | 127.37 +/- 2.67 | - | 4.56 +/- 0.00 |

## License and attribution

This branch is an unofficial fork of ggml-org/llama.cpp. Upstream code and the
TQ1_58 modifications are distributed under the MIT License. See LICENSE in the
repository root. The llama.cpp name refers to the upstream project.
