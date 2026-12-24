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
requested so the last layer is evaluated for every token.

4a. Pure ternary scale QAT v2 (60 steps, cosine LR, gradient clipping, 6,144 train / 2,048 validation tokens):

```bash
python scripts/muse-glimmer/qat_ffn_scales.py \
  --src-text baseline-text.gguf --src-vl baseline-VL.gguf \
  --out-text pure-qat.gguf --out-vl pure-qat-VL.gguf \
  --imatrix imatrix.gguf --calib-dir calib --steps 60 --lr 0.02 \
  --lr-schedule cosine --grad-clip 1.0 --train-tokens 6144 \
  --auto-recompute-trits
```

Add `--trit-ste --trit-lr 5e-3` to also update ternary weights with
straight-through Adam + gradient clipping from continuous normalized weights
(`clamp(w / alpha, -3, 3)`) and FP16 STE fake-quantization on `alpha`. On a
layer-0 check (6,144 train / 2,048 val tokens), `--trit-ste --trit-lr 5e-3`
lowered validation relative MSE from 0.0199 (scale-only) to 0.0185 (-7.0%,
2.48M trit flips), replacing an earlier sign-step implementation that diverged
to 0.6617. The published pure v2 GGUFs retain the existing scale-only weights.
`--trit-freeze-zeros` restricts updates to originally nonzero trits.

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
  MMQ, fused gate/up MMQ, and single-token decode, replacing the previous TQ2_0
  MMQ shadow plus separate decode shadows. Extra device memory drops from about
  10.0 GB to 4.7 GB for the pure model (6.7 GB to 3.1 GB for the hybrid model).
  Other GPU architectures stay on the TQ2_0 path without allocating duplicate
  B81 decode shadows, and device shadow caches are invalidated on buffer free
  and tensor mutation hooks.
- CPU fallback uses a shared TQ1_0 row cache guarded by 128 cache-line-padded
  distributed reader counters + writer drain, with full-row signatures and
  interval-overlap range invalidation on all host buffer frees (including
  `mmap`/`from_ptr`) and mutations; measured TG on 32 threads is 3.47 tok/s
  (up from 2.98 tok/s).
- Vulkan implements native TQ1_58 dequantize (1 thread per 256-weight block),
  get-rows, matvec (`vec4` loads, shared 81-entry trit LUT, `NUM_COLS`-reused
  decoding, multiply-high base-81), and full-block 16-chunk shared-memory
  matmul (`MmTypeA == GGML_TYPE_TQ1_58`). Verified full-power Radeon 8060S runs
  measure PP64 = 182.12 tok/s, PP128 = 311.44 tok/s, PP512 = 306.13 tok/s, and
  TG32 = 8.12–8.26 tok/s (up from 6.48 tok/s), matching ROCm0 greedy output.
  Metal matvec/matmul/dequantize kernels include row bounds checks and 32-lane
  SIMD decoding, but were not hardware-tested in the Windows build environment.
- Tests: `test-quantize-fns` covers TQ1_58 roundtrip, 4-row imatrix weighting,
  FP4/TQ1_58 row validation, and CPU row-cache invalidation (including
  concurrent 4-thread stress); `test-backend-ops` passes 16/16 TQ1_58 `MUL_MAT`
  cases on CPU, ROCm0, and Vulkan0; `gguf-py/tests` (21 tests) covers
  TQ1_58/FP4 quantizers, layer parsing, and repacking;
  `.github/workflows/muse-glimmer.yml` runs the CPU tests and Vulkan build.
- RDNA3.5 tuning with exclusive resources kept the existing J=128/I=64/128-thread/
  occupancy-3/Stream-K B81 MMQ tile and the FP4 GQA-16 FA tile (now with
  register-only E2M1 decoding). The best runtime settings are
  `-t 1 -b 2048 -ub 512 -ctk fp4 -ctv fp4 -fa on` (full-power verification:
  Pure PP128 376.50 / PP512 402.78 / TG64 22.73 t/s, depth-2048 TG64 21.70 t/s;
  Hybrid PP512 391.86 / TG64 17.93 t/s). `run-vl.bat` also defaults to
  `-ctk fp4 -ctv fp4 -fa on` and forwards extra CLI arguments.
- Hugging Face repositories keep 2 main TQ1_58 GGUFs at the root and store the
  lossless TQ1_0 compatibility repacks under `compat/`.
