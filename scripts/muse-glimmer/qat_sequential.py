#!/usr/bin/env python3
"""Multi-stage sequential (error-propagating) QAT v4 runner for Pure and Hybrid models.

The default single stage trains every layer on clean teacher `ffn_norm` activations.
With `--stages N` (for example 4: 0-12, 13-25, 26-38, 39-51), each subsequent stage
re-dumps `ffn_norm` from the partially quantized student GGUF so downstream layers
adapt to upstream quantization drift while matching the teacher's
`post_ffw_norm(ffn_out)`.
"""
import argparse
import os
import subprocess
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def build_stage_ranges(num_layers, num_stages):
    base, rem = divmod(num_layers, num_stages)
    ranges = []
    cur = 0
    for i in range(num_stages):
        cnt = base + (1 if i < rem else 0)
        ranges.append((cur, cur + cnt - 1))
        cur += cnt
    return ranges


def run_cmd(cmd, env=None):
    print(">>> " + " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, env=env)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=("pure", "hybrid"), required=True)
    ap.add_argument("--src-text", required=True)
    ap.add_argument("--out-text", required=True)
    ap.add_argument("--imatrix", required=True)
    ap.add_argument("--teacher-calib-dir", required=True)
    ap.add_argument("--student-calib-dir", required=True)
    ap.add_argument("--calib-dump-bin", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--chunks", type=int, default=28)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--parse-special", action="store_true")
    ap.add_argument("--train-tokens", type=int, default=12288)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=120)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--trit-lr", type=float, default=1e-2)
    ap.add_argument("--norm-lr", type=float, default=5e-3)
    ap.add_argument("--best-val-every", type=int, default=15)
    ap.add_argument("--polish-steps", type=int, default=20)
    ap.add_argument("--stages", type=int, default=1,
                    help="number of stages (1 = clean teacher activations [recommended]; >1 = experimental sequential student re-dump)")
    ap.add_argument("--start-stage", type=int, default=0)
    ap.add_argument("--num-layers", type=int, default=52)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    qat_script = os.path.join(
        SCRIPT_DIR,
        "qat_ffn_scales.py" if args.variant == "pure" else "qat_hybrid_scales.py",
    )
    ranges = build_stage_ranges(args.num_layers, args.stages)
    t0 = time.time()

    for stage_idx, (lo, hi) in enumerate(ranges):
        if stage_idx < args.start_stage:
            continue
        layer_spec = f"{lo}-{hi}"
        print(f"\n================ STAGE {stage_idx}/{args.stages - 1} ({args.variant.upper()} layers {layer_spec}) ================", flush=True)

        if stage_idx == 0:
            calib_x_dir = args.teacher_calib_dir
        else:
            os.makedirs(args.student_calib_dir, exist_ok=True)
            dump_cmd = [
                args.calib_dump_bin,
                "-m", args.out_text,
                "-f", args.corpus,
                "-o", args.student_calib_dir,
                "--chunks", str(args.chunks),
                "--ctx", str(args.ctx),
                "--tensors", "ffn_norm",
                "--layers", layer_spec,
                "-ngl", "99",
                "-t", "8",
            ]
            if args.parse_special:
                dump_cmd.append("--parse-special")
            run_cmd(dump_cmd)
            calib_x_dir = args.student_calib_dir

        qat_cmd = [
            sys.executable, "-u", qat_script,
            "--src-text", args.src_text,
            "--out-text", args.out_text,
            "--imatrix", args.imatrix,
            "--calib-dir", args.teacher_calib_dir,
            "--calib-x-dir", calib_x_dir,
            "--layers", layer_spec,
            "--steps", str(args.steps),
            "--batch-size", str(args.batch_size),
            "--lr", str(args.lr),
            "--lr-schedule", "cosine",
            "--grad-clip", "1.0",
            "--split-grad-clip",
            "--train-tokens", str(args.train_tokens),
            "--trit-ste",
            "--trit-lr", str(args.trit_lr),
            "--post-norm-loss",
            "--train-norms",
            "--norm-lr", str(args.norm_lr),
            "--auto-smooth-in",
            "--best-val-every", str(args.best_val_every),
            "--polish-steps", str(args.polish_steps),
            "--seed", str(args.seed + stage_idx),
        ]
        if stage_idx > 0 or args.start_stage > 0:
            qat_cmd.append("--skip-copy")
        run_cmd(qat_cmd)

    print(f"\n=== SEQUENTIAL QAT V4 ({args.variant.upper()}) COMPLETE in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
