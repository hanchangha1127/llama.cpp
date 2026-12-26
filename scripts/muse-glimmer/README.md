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
| Pure QAT v5 (published) | gate/up/down ternary, end-to-end logit KLD v5 | 8,761,160,864 B | 10,425,454,592 B | **9.69 +/- 0.29** | **0.546** |
| Hybrid QAT v5 (published) | gate/up ternary v5, down_proj source INT4 Q4_1 | 11,649,811,616 B | 13,314,105,344 B | **7.86 +/- 0.23** | **0.310** |
| Official Q4_K reference | all linears Q4_K | 15,686,273,440 B | - | 6.305 +/- 0.18 | 0 |

PPL/KLD were measured on WikiText-2 test, 32 chunks of 512 tokens, FP4 KV +
FlashAttention on Radeon 8060S (gfx1151). The official Q4_K reference with F16 KV
has PPL 6.241; the previous v2 hybrid QAT model with F16 KV has PPL 9.657. The
previous v2 scale-only release measured Pure 16.93 +/- 0.51 PPL / 1.178 KLD and
Hybrid 9.25 +/- 0.27 PPL / 0.503 KLD. The previous v4 release measured Pure
13.14 +/- 0.39 PPL / 0.904 KLD and Hybrid 8.35 +/- 0.24 PPL / 0.382 KLD; v5
starts from v4 with frozen ternary trits and optimizes FFN FP16 scales plus all
F32 norms end-to-end (0 extra bytes, 0% inference overhead).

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

4a. Pure ternary QAT v4 (published recipe: 120 steps, cosine LR, split gradient
clipping, 16,384 train / 2,048 validation tokens across WikiText-2 and
multi-domain chat/code/reasoning data with `--parse-special`):

```bash
python scripts/muse-glimmer/qat_ffn_scales.py \
  --src-text baseline-text.gguf --out-text pure-qat-v4.gguf \
  --imatrix imatrix.gguf --calib-dir calib_v4_teacher \
  --steps 120 --lr 0.02 --lr-schedule cosine --grad-clip 1.0 \
  --split-grad-clip --train-tokens 16384 --batch-size 2048 \
  --trit-ste --trit-lr 1e-2 --post-norm-loss --train-norms \
  --norm-lr 5e-3 --auto-smooth-in --best-val-every 15 \
  --polish-steps 20 --seed 42
python scripts/muse-glimmer/sync_vl_ffn.py \
  --src-text pure-qat-v4.gguf --src-vl baseline-VL.gguf \
  --out-vl pure-qat-v4-VL.gguf
```

The historical v2 recipe used 60 scale-only steps, 6,144 train / 2,048
validation tokens, and `--auto-recompute-trits`; the initial pass used 30 steps.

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

Full 52-layer QAT runs (v5 is published; v2/v3/v4 are historical comparisons):

| Variant | Method | WikiText-2 PPL | KLD vs official | Same top-1 |
| --- | --- | ---: | ---: | ---: |
| Hybrid v2 (previous) | scale-only, WikiText-2 6K | `9.254 ± 0.269` | `0.503 ± 0.009` | `73.24%` |
| Hybrid v3 (experimental) | `--trit-ste --trit-lr 1e-2`, WikiText-2 6K | `9.100 ± 0.266` (-1.67%) | `0.481 ± 0.009` (-4.37%) | `73.62%` |
| Hybrid v4 (previous) | `--trit-ste`, `--post-norm-loss --train-norms --auto-smooth-in --split-grad-clip --batch-size 2048 --steps 120 --best-val-every 15 --polish-steps 20`, 16K multi-domain | `8.349 ± 0.242` (-9.79% vs v2) | `0.382 ± 0.008` (-24.1% vs v2) | `76.48%` |
| **Hybrid v5 (E2E KLD, published)** | `qat_e2e_kld.py` starting from v4 (frozen trits; 54M FFN scales + 1.39M norms distilled end-to-end against Top-64+tail Q4_K logits, 65.5K unique tokens, 64 steps) | **`7.863 ± 0.229`** (**-5.8% vs v4**) | **`0.310 ± 0.007`** (**-18.9% vs v4**) | **`78.68%`** |
| Pure v2 (previous) | scale-only, WikiText-2 6K | `16.925 ± 0.508` | `1.178 ± 0.015` | - |
| Pure v3 (experimental) | `--trit-ste --trit-lr 1e-2`, WikiText-2 6K | `15.867 ± 0.474` (-6.25%) | `1.108 ± 0.015` (-5.95%) | `60.81%` |
| Pure v4 (previous) | same v4 recipe as Hybrid v4 | `13.135 ± 0.392` (-22.4% vs v2) | `0.904 ± 0.013` (-23.3% vs v2) | `64.82%` |
| **Pure v5 (E2E KLD, published)** | `qat_e2e_kld.py` starting from v4 (frozen trits; 81M FFN scales + 1.39M norms distilled end-to-end against Top-64+tail Q4_K logits, 65.5K unique tokens, 64 steps) | **`9.686 ± 0.293`** (**-26.3% vs v4**) | **`0.546 ± 0.010`** (**-39.6% vs v4**) | **`72.68%`** |

Key findings for v4 & v5 (applies identically to both Pure and Hybrid with 0 byte
size increase and 0% inference overhead):
- **Local QAT v4**: Muse Glimmer applies `rms_norm(ffn_out, 1e-8) * post_ffw_norm.weight`
  before adding FFN output to the residual stream; optimizing MSE in this
  post-norm residual space (`--post-norm-loss`) while keeping `post_ffw_norm.weight`
  frozen (preventing MSE shrinkage) and jointly optimizing F32 `ffn_norm.weight`
  (`--train-norms`) plus per-layer `--auto-smooth-in` (now refined to
  `--smooth-powers 0.0,0.1,0.2,0.3` with optional `--gptq-init` block-Cholesky
  initialization) drives the local QAT jump.
- **End-to-End Logit KLD Distillation v5 (`qat_e2e_kld.py`)**: Starting from v4
  weights with ternary trits frozen in 2-bit packed GPU storage and frozen `Q4_1`
  weights packed on GPU (~9.4–11.7 GiB VRAM), `qat_e2e_kld.py` runs the exact
  52-layer Muse Glimmer graph (including SWA/NoPE `rope_pattern` verified by a
  mandatory pre-training parity gate: 99.61% / 98.05% Top-1 match and ~0.001
  self-KLD vs `llama.cpp`) with gradient checkpointing and directly minimizes
  exact (K+1)-bin KL Divergence against `llama-calib-dump --logits-topk 64`
  official `Q4_K` teacher logits. Optimizing all FFN FP16 scales + all F32
  residual/output norms with decoupled trust-region anchoring eliminates
  cross-layer drift: **Pure PPL drops `13.14 -> 9.69` (`-26.3%`, KLD `0.904 -> 0.546`,
  closing 50.5% of the remaining gap to Q4_K)** and eliminates greedy repetition
  loops on coding prompts; **Hybrid PPL drops `8.35 -> 7.86` (`-5.8%`, KLD
  `0.382 -> 0.310`, closing 23.7% of the remaining gap to Q4_K)**.
- Use `sync_vl_ffn.py` to losslessly copy all trained FFN + norm tensors
  (`blk.*.{ffn_gate,ffn_up,ffn_down,ffn_norm,post_ffw_norm,attn_norm,post_attention_norm}.weight`
  and `output_norm.weight`) from a text GGUF into a VL GGUF in seconds without
  retraining. `qat_sequential.py` wraps single- or multi-stage local runs.
- `llama-calib-dump` supports `--tensors` (or `--tensors none`), `--layers`,
  `--chunk-offset`, `--parse-special`, and `--logits-topk K` (saving `tokens.bin`,
  `topk_ids.bin`, `topk_probs.bin`, `tail_probs.bin`, `lse.bin`, `meta.txt`).

Reproduce QAT v5 (End-to-End Logit KLD Distillation from v4):

```bash
llama-calib-dump -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf -f train_corpus.txt \
  -o teacher_train --chunks 128 --ctx 512 --tensors none --logits-topk 64 \
  --parse-special -ngl 99 -t 16
llama-calib-dump -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf -f valid_corpus.txt \
  -o teacher_valid --chunks 16 --ctx 512 --tensors none --logits-topk 64 \
  --parse-special -ngl 99 -t 16
python scripts/muse-glimmer/qat_e2e_kld.py \
  --src hybrid-qat-v4.gguf --out hybrid-qat-v5.gguf \
  --train-dir teacher_train --valid-dir teacher_valid \
  --epochs 1 --grad-accum 2 --lr-alpha 3e-3 --lr-norm 1e-3 --anchor-wd 0.5
python scripts/muse-glimmer/qat_e2e_kld.py \
  --src pure-qat-v4.gguf --out pure-qat-v5.gguf \
  --train-dir teacher_train --valid-dir teacher_valid \
  --epochs 1 --grad-accum 2 --lr-alpha 4e-3 --lr-norm 1.5e-3 --anchor-wd 0.5
```

Published Hugging Face GGUFs carry v5 weights for text, VL, and compat TQ1_0;
v4 and earlier remain historical comparisons.

For an intermediate-quality variant, `convert_ffn_down_q4_1.py --layers 0-3,48-51`
converts any comma-separated list of layer indices or ranges to Q4_1, producing
a model between the pure and hybrid sizes.

4b. Hybrid QAT v4 (down_proj fixed to Q4_1; gate/up trits, scales, and ffn_norm trained):

```bash
python scripts/muse-glimmer/convert_ffn_down_q4_1.py \
  --src baseline-text.gguf --out hybrid-base-text.gguf --which down
python scripts/muse-glimmer/convert_ffn_down_q4_1.py \
  --src baseline-VL.gguf --out hybrid-base-VL.gguf --which down
python scripts/muse-glimmer/qat_hybrid_scales.py \
  --src-text hybrid-base-text.gguf --out-text hybrid-qat-v4.gguf \
  --imatrix imatrix.gguf --calib-dir calib_v4_teacher \
  --steps 120 --lr 0.02 --lr-schedule cosine --grad-clip 1.0 \
  --split-grad-clip --train-tokens 16384 --batch-size 2048 \
  --trit-ste --trit-lr 1e-2 --post-norm-loss --train-norms \
  --norm-lr 5e-3 --auto-smooth-in --best-val-every 15 \
  --polish-steps 20 --seed 42
python scripts/muse-glimmer/sync_vl_ffn.py \
  --src-text hybrid-qat-v4.gguf --src-vl hybrid-base-VL.gguf \
  --out-vl hybrid-qat-v4-VL.gguf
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
- Eighth-pass GPU runtime additions include multi-warp 2-row B81/Q4_1 MMVQ,
  a GLU -> Q8_1 scratch epilogue, a 4-projection Q4_1 `2+2` launch, the 5-node
  post-norm + add + pre-norm dual-output kernel, direct RoPE -> FP4 SET_ROWS
  fusion, and opt-in in-place shadow replacement
  (`GGML_CUDA_TQ1_REPLACE_SHADOW=1` / `GGML_VK_TQ1_REPLACE_SHADOW=1`). The
  B81 MMQ scale loader distributes `bxi->d` by row; a shared-memory LDS copy of
  the 81-entry LUT was measured slower on PP and reverted.
- CPU fallback uses contiguous per-tensor TQ1_58->TQ1_0 shadow ranges (`MUL_MAT`
  2D/3D/4D + `MUL_MAT_ID` active expert slices) with a lock-free reader fast
  path in `ggml_cpu_tq1_58_prepare_range()`, atomic range-list pointers,
  overlapping/growing range eviction, a thread-local range cache, and reader
  depth amortized per matmul chunk. Direct/non-contiguous rows use the
  signature-checked row cache; all host buffer frees (including `mmap`/`from_ptr`)
  and mutations invalidate overlapping ranges. AVX-512 kernels cover 4-block
  VBMI+VNNI `TQ1_0 x Q8_K`, 512-bit 2-block VNNI `Q4_1 x Q8_1`, and
  single-pass 64-weight AVX-512BW+VNNI `FP4 x Q8_0`, with AVX2 fallbacks.
  Eighth-pass CPU additions include AVX-512/AVX2 `quantize_row_q8_K` and
  AVX-512 `quantize_row_q8_1`, parallel range shadow fill with reader-pinned
  pointers, F16C `q4_1` scale loads, and `llamafile_sgemm` AVX-512 kernels for
  `Q4_1 x Q8_1` and `TQ1_0 x Q8_K`.
- Vulkan implements native TQ1_58 dequantize/get-rows/matvec/matmul, a lazy
  GPU `TQ1_0` shadow cache (`tq1_58_to_tq1_0.comp`, ~4.37 GB Pure / ~2.91 GB
  Hybrid, automatically invalidated on buffer free/clear/write/copy, opt-out via
  `GGML_VK_TQ1_58_NO_SHADOW=1`), integer `TQ1_0 × Q8_1` (`dotPacked4x8EXT`)
  single-pass `mul_mat_vec_tq1_0_q8_1.comp` decode (default on RDNA3/RDNA4
  too; 21.19 vs 20.80 t/s against the LUT path), dense Gate+Up+GLU fusion,
  integer cooperative-matrix `TQ1_0` prompt processing (`mul_mmq_cm1` for
  `MUL_MAT` and `MUL_MAT_ID`) plus non-coopmat `mul_mmq.comp` `TQ1_0 x Q8_1`
  fallback, a direct `RMS_NORM + MUL + ROPE + SET_ROWS(FP4)` variant, and
  native `GGML_TYPE_FP4` KV cache (`SET_ROWS`, IEEE-754 RTE `CPY`,
  `dequant_fp4_transpose`, `FLASH_ATTN_EXT`). Muse Glimmer's default graph has
  a Hadamard KV rotation between RoPE and SET_ROWS, so its active RoPE path is
  the 3-node `RMS_NORM + MUL + ROPE` fusion; the direct FP4 path was verified
  with `LLAMA_ATTN_ROT_DISABLE=1` (fusion ON/OFF identical).
- Tests: `test-quantize-fns` (0 failed) covers TQ1_58 roundtrip, AVX-512/AVX2
  `Q4_1`/`TQ1_0`/`FP4` dots, 4-row imatrix weighting, FP4/TQ1_58 validation,
  CPU row-cache invalidation + 4-thread stress, and CPU range-cache growth /
  aligned sub-view reuse / `mul_mat_id` / concurrent mutation stress, plus the
  new `q8_K` signed-max tie test; `test-backend-ops` passes `MUL_MAT` and
  `MUL_MAT_ID` (`q4_1|tq1_0|tq1_58|fp4`) 232/232 on CPU and ROCm0, ROCm0
  `ROPE`/`RMS_NORM` 835/835 and FP4 `SET_ROWS`/`CPY`/`FLASH_ATTN_EXT` 44/44,
  Vulkan0 `MUL_MAT`/`MUL_MAT_ID` plus replace/no-shadow/non-coopmat checks,
  `ROPE`/`RMS_NORM` 855/855 and FP4 misc 16/16; `gguf-py/tests` passes 19 and
  skips 4. Eighth-pass benchmarks (`-t 1 -fa on -ctk fp4 -ctv fp4`, 3 reps):
  Vulkan Pure PP128/PP512/TG64 = 360.34/410.18/21.19, Hybrid = 380.21/397.31/17.24;
  ROCm Pure = 413.99/442.48/23.04, Hybrid = 391.69/418.03/17.41; CPU Pure
  PP128/TG64 = 127.37/4.56.
- RDNA3.5 tuning with exclusive resources kept the J=128/I=64/128-thread/
  occupancy-3/Stream-K B81 MMQ tile (single 32-bit `memcpy` global loads and
  pure 32-bit B81 decode extraction) and the FP4 GQA-16 FA tile. The best
  runtime settings are `-t 1 -b 2048 -ub 512 -ctk fp4 -ctv fp4 -fa on`.
  `run-vl.bat` also defaults to `-ctk fp4 -ctv fp4 -fa on` and forwards extra
  CLI arguments.
- Hugging Face repositories keep 2 main TQ1_58 GGUFs at the root and store the
  lossless TQ1_0 compatibility repacks under `compat/`.
