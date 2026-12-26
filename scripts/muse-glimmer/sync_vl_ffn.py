#!/usr/bin/env python3
"""Fast lossless sync of trained LLM FFN + norm tensors from a text GGUF into a VL GGUF.

Copies matching `blk.*.{ffn_gate,ffn_up,ffn_down,ffn_norm,post_ffw_norm,attn_norm,post_attention_norm}.weight`
and `output_norm.weight` tensors byte-for-byte after verifying type and shape
compatibility. Works for both Pure (all ternary) and Hybrid (Q4_1 down_proj) models,
including End-to-End KLD distilled (QAT v5) checkpoints.
"""
import argparse
import importlib.util
import os
import shutil
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("qgen", os.path.join(SCRIPT_DIR, "quantize_ffn_ternary_gguf.py"))
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)

SYNC_SUFFIXES = (
    ".ffn_gate.weight",
    ".ffn_up.weight",
    ".ffn_down.weight",
    ".ffn_norm.weight",
    ".post_ffw_norm.weight",
    ".attn_norm.weight",
    ".post_attention_norm.weight",
)
SYNC_EXACT = ("output_norm.weight",)


def tensor_nbytes(info):
    t = info["type"]
    ne = 1
    for d in info["dims"]:
        ne *= d
    if t == 0:  # F32
        return ne * 4
    if t == 1:  # F16
        return ne * 2
    if t == 3:  # Q4_1: 32 weights -> 20 bytes
        assert ne % 32 == 0
        return (ne // 32) * 20
    if t == 34:  # TQ1_0: 256 weights -> 54 bytes
        assert ne % 256 == 0
        return (ne // 256) * 54
    if t == 144:  # TQ1_58: 256 weights -> 53 bytes
        assert ne % 256 == 0
        return (ne // 256) * 53
    raise ValueError(f"Unsupported tensor type {t} for {info['name']}")


def sync_vl_ffn(src_text, src_vl, out_vl, in_place=False):
    same = os.path.abspath(src_vl) == os.path.abspath(out_vl)
    if same and not in_place:
        raise ValueError("--out-vl equals --src-vl; pass --in-place to modify in place")

    t0 = time.time()
    if not same:
        os.makedirs(os.path.dirname(os.path.abspath(out_vl)), exist_ok=True)
        shutil.copyfile(src_vl, out_vl)
        print(f"copied VL base in {time.time() - t0:.1f}s", flush=True)

    with open(src_text, "rb") as ft:
        ht = q.parse_gguf_header(ft.read(16 * 1024 * 1024))
    with open(out_vl, "rb") as fv:
        hv = q.parse_gguf_header(fv.read(16 * 1024 * 1024))

    tmap = {inf["name"]: inf for inf in ht["infos"]}
    vmap = {inf["name"]: inf for inf in hv["infos"]}

    targets = [
        name for name in sorted(tmap)
        if name in SYNC_EXACT or (name.startswith("blk.") and any(name.endswith(sfx) for sfx in SYNC_SUFFIXES))
    ]
    if not targets:
        raise RuntimeError("No matching FFN/norm tensors found in --src-text")

    copied_bytes = 0
    with open(src_text, "rb") as ft, open(out_vl, "r+b") as fv:
        for name in targets:
            if name not in vmap:
                raise KeyError(f"Tensor {name} missing in VL GGUF")
            ti, vi = tmap[name], vmap[name]
            if ti["type"] != vi["type"] or ti["dims"] != vi["dims"]:
                raise ValueError(
                    f"Mismatch for {name}: text=({ti['type']}, {ti['dims']}) vs vl=({vi['type']}, {vi['dims']})"
                )
            nb = tensor_nbytes(ti)
            ft.seek(ht["data_start"] + ti["offset"])
            fv.seek(hv["data_start"] + vi["offset"])
            rem = nb
            while rem > 0:
                chunk = ft.read(min(rem, 16 * 1024 * 1024))
                if not chunk:
                    raise EOFError(f"Unexpected EOF while reading {name}")
                fv.write(chunk)
                rem -= len(chunk)
            copied_bytes += nb

    print(
        f"synced {len(targets)} tensors ({copied_bytes / (1024**3):.2f} GiB) in {time.time() - t0:.1f}s",
        flush=True,
    )
    return len(targets), copied_bytes


def main():
    ap = argparse.ArgumentParser(description="Sync trained FFN & norm tensors from text GGUF to VL GGUF")
    ap.add_argument("--src-text", required=True, help="Trained text-only GGUF")
    ap.add_argument("--src-vl", required=True, help="Base VL GGUF to copy from")
    ap.add_argument("--out-vl", required=True, help="Output VL GGUF (may equal --src-vl with --in-place)")
    ap.add_argument("--in-place", action="store_true", help="Modify --src-vl in place when --out-vl == --src-vl")
    args = ap.parse_args()
    sync_vl_ffn(args.src_text, args.src_vl, args.out_vl, in_place=args.in_place)


if __name__ == "__main__":
    main()
