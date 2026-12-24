# Muse Glimmer 1.5 FFN ternary and FP4 KV tooling

This directory contains the quantization, calibration, QAT, and Windows launcher
scripts for the `muse-glimmer-ffn-1.58bit` branch of llama.cpp. The runtime adds
`GGML_TYPE_TQ1_58` (base-3 packed ternary FFN weights), `GGML_TYPE_FP4` (E2M1 KV
cache with FP16 scales), RDNA3.5 kernels, and Muse Glimmer graph fusions.

## Model variants

Both variants keep attention, embeddings, LM head, norms, and the vision encoder
in the source INT4 format (converted to GGUF Q4_1). They differ only in the FFN
precision and scale calibration.

| Variant | FFN layout | Text GGUF | VL GGUF | WikiText-2 PPL | KLD vs official |
| --- | --- | ---: | ---: | ---: | ---: |
| Pure QAT v2 | gate/up/down ternary, layer-wise scale QAT | 8,761,160,864 B | 10,425,454,592 B | 16.93 +/- 0.51 | 1.178 |
| Hybrid QAT v2 | gate/up ternary QAT, down_proj source INT4 Q4_1 | 11,649,811,616 B | 13,314,105,344 B | 9.25 +/- 0.27 | 0.503 |
| Official Q4_K reference | all linears Q4_K | 15,686,273,440 B | - | 6.305 +/- 0.18 | 0 |

PPL/KLD were measured on WikiText-2 test, 32 chunks of 512 tokens, FP4 KV +
FlashAttention on Radeon 8060S (gfx1151). The official Q4_K reference with F16 KV
has PPL 6.241; the hybrid QAT model with F16 KV has PPL 9.657.

The pure variant preserves the 1.58-bit ternary FFN format for all 156 FFN
matrices. The hybrid variant keeps `down_proj` in the exact source INT4 (Q4_1)
for better quality and chat-template stability while keeping `gate_proj` and
`up_proj` ternary.

## Build the helper tools

```bash
cmake -S . -B build-hip -G Ninja -DGGML_HIP=ON -DGPU_TARGETS=gfx1151 \
  -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_SERVER=ON
cmake --build build-hip --target llama-completion llama-server llama-mtmd-cli \
  llama-bench llama-perplexity llama-imatrix llama-calib-dump -j
```

## Reproduce the models

1. Download the source INT4 safetensors (`meta-models/Muse-Glimmer-1.5-30B-INT4`)
   and the official GGUFs (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` and
   `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`).
2. Build the baseline ternary GGUFs and upgrade the FFN tensor headers:

```bash
python scripts/muse-glimmer/quantize_ffn_ternary_gguf.py \
  --source-dir /path/to/Muse-Glimmer-1.5-30B-INT4 \
  --work-dir /path/to/work --out-dir /path/to/output \
  --official-main /path/to/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --official-mmproj /path/to/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf \
  --workers 12
python scripts/muse-glimmer/upgrade_gguf_tq1_58.py \
  --text /path/to/output/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit.gguf \
  --vl /path/to/output/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-VL.gguf \
  --work-dir /path/to/work --report /path/to/output/quantization_report.json
```

3. Collect calibration data from the official Q4_K GGUF (WikiText-2 train):

```bash
llama-imatrix -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf -f wiki.train.raw \
  -o imatrix.gguf --chunks 32 -c 512 -b 512 -ub 512 -ngl 99 --fit off --no-ppl
llama-calib-dump -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf -f wiki.train.raw \
  -o calib --chunks 4 --ctx 512 -ngl 99 -t 8
```

`llama-calib-dump` writes `ffn_norm-<layer>.bin` (FFN input) and
`ffn_out-<layer>.bin` (FFN output target) for all 52 layers. All token logits are
requested so the last layer is evaluated for every token. Missing output
directories are created automatically and each tensor file is truncated on first
write so re-runs into the same directory do not append duplicate data.

4a. Pure ternary scale QAT v2 (60 steps, cosine LR, gradient clipping, 6,144 train / 2,048 validation tokens):

```bash
python scripts/muse-glimmer/qat_ffn_scales.py \
  --src-text baseline-text.gguf --src-vl baseline-VL.gguf \
  --out-text pure-qat.gguf --out-vl pure-qat-VL.gguf \
  --imatrix imatrix.gguf --calib-dir calib --steps 60 --lr 0.02 \
  --lr-schedule cosine --grad-clip 1.0 --train-tokens 6144 \
  --auto-recompute-trits
```

Add `--trit-ste --trit-lr 1e-2` to either `qat_ffn_scales.py` or
`qat_hybrid_scales.py` to also update ternary weights with straight-through
Adam + gradient clipping from continuous normalized weights
(`clamp(w / alpha, -3, 3)`) and FP16 STE fake-quantization on `alpha`. The
ternary/scale STE is a fused `torch.autograd.Function`
(`_TernaryScaleBF16STE`) that emits the BF16 weight directly and saves int8
trits for backward, avoiding several full-size FP32 temporaries per matrix.
Each layer logs the percentage of flipped trits, and the run ends with the
mean initial/final validation relative MSE and total flip rate.
`--trit-freeze-zeros` restricts updates to originally nonzero trits.

`--src-vl` / `--out-vl` are optional in both QAT scripts: omit them to write a
text-only experimental GGUF (for example into a staging directory) without
copying the VL file. `--layers A-B --skip-copy` resumes an interrupted run on
an existing output file.

Layer 0 / 19 sweep (6,144 train / 2,048 val tokens, 60 steps, cosine LR):

| Variant | Layer | scale-only v2 | `--trit-lr 5e-3` | `--trit-lr 1e-2` |
| --- | ---: | ---: | ---: | ---: |
| Hybrid | 0 | 0.0083 | 0.0077 | **0.0076** (0.71% flips) |
| Hybrid | 19 | 0.1274 | 0.1224 | **0.1193** (0.27% flips) |
| Pure | 0 | 0.0199 | 0.0186 | **0.0182** (1.06% flips) |
| Pure | 19 | 0.2318 | 0.2232 | **0.2178** (0.30% flips) |

Full 52-layer experimental runs with `--trit-ste --trit-lr 1e-2` (staged
separately, published v2 GGUFs unchanged):

| Variant | 52-layer mean val rel MSE | Mean trit flips | WikiText-2 PPL (v2 -> v3) | KLD vs official (v2 -> v3) |
| --- | ---: | ---: | ---: | ---: |
| Hybrid v3 (experimental) | `0.1391 -> 0.0724` | `0.53%` | `9.254 -> 9.100` (-1.67%) | `0.503 -> 0.481` (-4.37%) |
| Pure v3 (experimental) | `0.2635 -> 0.1273` | `0.65%` | `16.925 -> 15.867` (-6.25%) | `1.178 -> 1.108` (-5.95%) |

The published pure and hybrid v2 GGUFs retain the existing scale-only weights.

For an intermediate-quality variant, `convert_ffn_down_q4_1.py --layers 0-3,48-51`
converts any comma-separated list of layer indices or ranges to Q4_1, producing
a model between the pure and hybrid sizes.

4b. Hybrid QAT v2 (down_proj fixed to Q4_1, gate/up scales trained):

```bash
python scripts/muse-glimmer/convert_ffn_down_q4_1.py \
  --src baseline-text.gguf --out hybrid-base-text.gguf --which down
python scripts/muse-glimmer/convert_ffn_down_q4_1.py \
  --src baseline-VL.gguf --out hybrid-base-VL.gguf --which down
python scripts/muse-glimmer/qat_hybrid_scales.py \
  --src-text hybrid-base-text.gguf --src-vl hybrid-base-VL.gguf \
  --out-text hybrid-qat.gguf --out-vl hybrid-qat-VL.gguf \
  --imatrix imatrix.gguf --calib-dir calib --steps 60 --lr 0.02 \
  --lr-schedule cosine --grad-clip 1.0 --train-tokens 6144 \
  --auto-recompute-trits
```

5. Patch file type and quantization metadata in place (keeps tensor offsets):

```bash
python scripts/muse-glimmer/patch_gguf_metadata.py --path pure-qat.gguf --variant pure
python scripts/muse-glimmer/patch_gguf_metadata.py --path hybrid-qat.gguf --variant hybrid
```

## TQ1_0 compatibility repack

`repack_tq1_0.py` losslessly converts the published TQ1_58 FFN tensors to the
standard TQ1_0 layout (54-byte blocks, `general.file_type = 36`) so the model can
run on upstream llama.cpp builds, and can convert TQ1_0 back to TQ1_58:

```bash
python scripts/muse-glimmer/repack_tq1_0.py \
  --src Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit.gguf \
  --dst compat/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-TQ1_0.gguf
python scripts/muse-glimmer/repack_tq1_0.py \
  --src compat/Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-TQ1_0.gguf \
  --dst Muse-Glimmer-1.5-30B-INT4-FFN-1.58bit-TQ1_58.gguf --to tq1_58
```

Every trit and FP16 scale is preserved and checked per chunk. `--jobs` controls
parallel tensor conversion (default `min(8, CPU count)`), and other tensor types
in the GGUF are sized with the gguf-py quantization table so mixed-type files
repack as well. Use `--dry-run` to inspect the size and tensor changes, or
`--file-type` to override the output metadata. The fork's `llama-quantize` also
accepts `TQ1_58` and `TQ1_58_HYBRID` directly, and uses the imatrix weights for
the TQ1_58 scale calibration when `--imatrix` is supplied.

## Windows quick start

The GitHub release contains prebuilt `bin/` binaries and the minimal ROCm
runtime for gfx1151. Unzip it, then run `download-text-hybrid.bat` (or
`download-text.bat` for the pure variant) and `run-text.bat`, `run-server.bat`,
or `run-vl.bat image.png`. The launchers set `PATH`, `HIP_PATH`, and
`ROCBLAS_PATH` and use `-ngl 99 --fit off -ctk fp4 -ctv fp4 -fa on` by default.
The release also includes `download-*-tq1_0.bat` helpers for the upstream-compatible
TQ1_0 repacks and bundles the repacker/QAT scripts under `scripts/`.

## Backend and verification notes

- RDNA3.5/RDNA4_M uses one compact 58-byte base-81 shadow per TQ1_58 tensor for
  MMQ, fused gate/up MMQ, and single-token decode (with L1-cached
  `k_tq1_b81_lut[81]` also shared by batch `vec_dot_tq1_b81_q8_1_generic`),
  replacing the previous TQ2_0 MMQ shadow plus separate decode shadows. Extra
  device memory drops from about 10.0 GB to 4.7 GB for the pure model (6.7 GB
  to 3.1 GB for the hybrid model). Non-contiguous `TQ1_58` tensors safely fall
  back instead of aborting, GPU `GGML_OP_CPY` supports `F32 <-> FP4` with
  CPU-aligned FP16 scale rounding, and `dequantize_block_tq1_58` decodes one
  full block per thread using multiply-high base-3 math. Other GPU
  architectures stay on the TQ2_0 path without allocating duplicate B81 decode
  shadows, and device shadow caches are invalidated on buffer free and tensor
  mutation hooks.
- CPU fallback uses a shared TQ1_0 row cache guarded by 128 cache-line-padded
  distributed reader counters + writer drain, with full-row signatures and
  interval-overlap range invalidation on all host buffer frees (including
  `mmap`/`from_ptr`) and mutations; measured TG on 32 threads is 3.47 tok/s
  (up from 2.98 tok/s).
- Vulkan implements native TQ1_58 dequantize/get-rows/matvec/matmul, a lazy
  GPU `TQ1_0` shadow cache (`tq1_58_to_tq1_0.comp`, ~4.37 GB Pure / ~2.91 GB
  Hybrid, automatically invalidated on buffer free/clear/write/copy, opt-out via
  `GGML_VK_TQ1_58_NO_SHADOW=1`), an optimized 256-entry LUT `mul_mat_vec_tq1_0.comp`
  (`NUM_ROWS = 4`, hoisted scale `d`, shared activation loads), integer
  cooperative-matrix `TQ1_0` prompt processing (`mul_mmq_cm1` with fused
  128-element half-block prefetch, sequential `*3` SWAR unpacking
  `tq1_0_unpack4_i8`, and shared `buf_a_d[BM]` scales for both `MUL_MAT` and
  `MUL_MAT_ID`), and native `GGML_TYPE_FP4` KV cache (`SET_ROWS`, IEEE-754 RTE
  `CPY`, `dequant_fp4_transpose`, `FLASH_ATTN_EXT`). Verified Radeon 8060S runs
  measure Pure F16 KV PP512 = 389.46 +/- 9.99 tok/s (up +16.4% from 334.65 tok/s;
  TG32 = 20.33 / TG64 = 20.37 tok/s, 3.14x over original 6.48 tok/s and matching
  the optimized `TQ1_0` repack at 20.48 tok/s), Pure FP4 KV PP512 = 385.27 +/-
  9.67 tok/s (+12.5%, TG64 = 19.62 tok/s), and Hybrid FP4 KV PP512 = 371.12 +/-
  4.24 tok/s (+15.7%, TG64 = 14.87 tok/s), matching ROCm0 greedy output on Pure
  and Hybrid F16 KV and 4-chunk WikiText-2 PPL (20.28 +/- 1.80 vs 20.07 +/- 1.77).
  Metal matvec/matmul/dequantize kernels include row bounds checks and 32-lane
  SIMD decoding, but were not hardware-tested in the Windows build environment.
- Tests: `test-quantize-fns` covers TQ1_58 roundtrip, AVX2 `ggml_vec_dot_fp4_q8_0`,
  4-row imatrix weighting, FP4/TQ1_58 row validation, and CPU row-cache
  invalidation (including concurrent 4-thread stress); `test-backend-ops` passes
  19/19 TQ1_58 `MUL_MAT` cases on CPU/ROCm0 (18/18 on Vulkan0 both shadow ON
  and `NO_SHADOW=1`), 16/16 `MUL_MAT` tq1_0 and 16/16 `MUL_MAT_ID` tq1_58/tq1_0
  on Vulkan0, plus 8/8 `SET_ROWS` fp4, 5/5 `CPY` fp4, and 25/25
  `FLASH_ATTN_EXT` fp4 across CPU, ROCm0, and Vulkan0; `gguf-py/tests` (21
  tests) covers TQ1_58/FP4 quantizers, layer parsing, and repacking;
  `.github/workflows/muse-glimmer.yml` runs the CPU TQ1_58 + FP4 tests and
  Vulkan build.
- RDNA3.5 tuning with exclusive resources kept the existing J=128/I=64/128-thread/
  occupancy-3/Stream-K B81 MMQ tile (upgraded to single 32-bit `memcpy` global
  loads and pure 32-bit B81 decode extraction) and the FP4 GQA-16 FA tile (with
  register-only E2M1 decoding and RDNA4_M support). The best runtime settings
  are `-t 1 -b 2048 -ub 512 -ctk fp4 -ctv fp4 -fa on` (full-power verification:
  Pure PP4 80.08 / PP128 393.56 / PP512 423.36 / TG64 22.45–22.89 t/s,
  depth-2048 TG64 21.70 t/s; Hybrid PP4 59.72–60.90 / PP512 397.04–399.97 /
  TG64 17.39–17.91 t/s). `run-vl.bat` also defaults to `-ctk fp4 -ctv fp4 -fa on`
  and forwards extra CLI arguments.
- Hugging Face repositories keep 2 main TQ1_58 GGUFs at the root and store the
  lossless TQ1_0 compatibility repacks under `compat/`.
