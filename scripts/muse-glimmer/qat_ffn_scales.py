#!/usr/bin/env python3
"""Layer-wise QAT of ternary FFN scales for all 52 layers, writing new text and VL GGUFs."""
import argparse
import importlib.util
import math
import os
import shutil
import time

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
ROOT = os.environ.get("MUSE_SOURCE_DIR", os.path.join(PROJECT_DIR, "Muse-Glimmer-1.5-30B-INT4"))
WORK_DIR = os.environ.get("MUSE_WORK_DIR", os.path.join(PROJECT_DIR, "work"))
spec = importlib.util.spec_from_file_location("qgen", os.path.join(SCRIPT_DIR, "quantize_ffn_ternary_gguf.py"))
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)


def load_imatrix(path):
    with open(path, "rb") as f:
        hdr = q.parse_gguf_header(f.read(16 * 1024 * 1024))
        f.seek(hdr["data_start"])
        data = f.read()
    out = {}
    for inf in hdr["infos"]:
        if inf["name"].endswith(".in_sum2"):
            out[inf["name"][:-8]] = np.frombuffer(
                data, dtype=np.float32, count=inf["dims"][0], offset=inf["offset"]
            ).copy()
    return out


def load_proj_gpu(shards, layer, mod, s=None):
    prefix = f"model.language_model.layers.{layer}.mlp.{mod}"
    packed = torch.from_numpy(np.array(shards.get(prefix + ".weight_packed", np.uint8), copy=True)).cuda()
    scale = torch.from_numpy(np.array(shards.get(prefix + ".weight_scale", np.float16), copy=True)).cuda().float()
    offset = torch.from_numpy(np.array(shards.get(prefix + ".weight_offset", np.float16), copy=True)).cuda().float()
    N, K2 = packed.shape
    K = K2 * 2
    G = scale.shape[1]
    qq = torch.empty((N, K), dtype=torch.uint8, device="cuda")
    qq[:, 0::2] = packed & 0x0F
    qq[:, 1::2] = packed >> 4
    w = (qq.view(N, G, 256).float() + offset[..., None]) * scale[..., None]
    w = w.to(torch.bfloat16).float().contiguous()
    del qq, packed, scale, offset
    aw = w.abs()
    if s is None:
        alpha = aw.mean(dim=-1)
    else:
        sw = torch.from_numpy(s.astype(np.float32)).cuda().view(1, G, 256)
        alpha = (aw * sw).sum(dim=-1) / sw.sum(dim=-1)
    for _ in range(3):
        inv = torch.where(alpha > 0, 1.0 / alpha, torch.zeros_like(alpha))
        t = torch.clamp(torch.round(w * inv[..., None]), -1.0, 1.0)
        mask = t != 0
        if s is None:
            num = torch.where(mask, aw, torch.zeros_like(aw)).sum(dim=-1)
            den = mask.sum(dim=-1).float()
        else:
            num = (torch.where(mask, aw, torch.zeros_like(aw)) * sw).sum(dim=-1)
            den = (mask.float() * sw).sum(dim=-1)
        alpha = torch.where(den > 0, num / den, torch.zeros_like(alpha))
    a16 = alpha.half().float()
    inv = torch.where(a16 > 0, 1.0 / a16, torch.zeros_like(a16))
    t = torch.clamp(torch.round(w * inv[..., None]), -1.0, 1.0).contiguous()
    return t, a16.contiguous(), w


class _TernaryScaleBF16STE(torch.autograd.Function):
    """Fused ternary STE + FP16 scale STE returning a BF16 [N, G*256] weight matrix.

    Mathematically identical to:
        T = clamp(round(trit_float), -1, 1) + (trit_float - trit_float.detach())
        a = exp(log_alpha).half().float() + (exp(log_alpha) - exp(log_alpha).detach())
        W = (T * a[..., None]).reshape(N, G*256).to(bfloat16)
    while avoiding multiple full-matrix FP32 temporaries and saving int8 trits for backward.
    """

    @staticmethod
    def forward(ctx, trit_src, log_alpha, mask):
        a_f32 = torch.exp(log_alpha)
        a_f16 = a_f32.half().float()
        if ctx.needs_input_grad[0]:
            tq = trit_src.round().clamp_(-1.0, 1.0)
            if mask is not None:
                tq.mul_(mask)
            tq_i8 = tq.to(torch.int8)
            w_bf16 = (tq * a_f16[..., None]).to(torch.bfloat16)
        else:
            tq_i8 = trit_src if trit_src.dtype == torch.int8 else trit_src.to(torch.int8)
            w_bf16 = (tq_i8.to(torch.float32) * a_f16[..., None]).to(torch.bfloat16)
        ctx.save_for_backward(tq_i8, a_f32, a_f16, mask)
        return w_bf16.reshape(w_bf16.shape[0], -1)

    @staticmethod
    def backward(ctx, grad_w_bf16):
        tq_i8, a_f32, a_f16, mask = ctx.saved_tensors
        N, G, B = tq_i8.shape
        gw = grad_w_bf16.view(N, G, B).float()
        grad_log_alpha = (gw * tq_i8).sum(dim=-1) * a_f32
        grad_trit = None
        if ctx.needs_input_grad[0]:
            grad_trit = gw.mul_(a_f16[..., None])
            if mask is not None:
                grad_trit.mul_(mask)
        return grad_trit, grad_log_alpha, None


class LayerFFN(torch.nn.Module):
    def __init__(self, params, trit_ste=False, trit_freeze_zeros=False):
        super().__init__()
        self.trit_freeze_zeros = trit_freeze_zeros
        self.log_alpha = torch.nn.ParameterDict()
        self.trit_float = torch.nn.ParameterDict() if trit_ste else None
        self.trit_mask = {}
        for mod, (T, a, w) in params.items():
            t_i8 = T.round().to(torch.int8).contiguous()
            self.register_buffer("T_" + mod, t_i8)
            if trit_ste:
                # Initialize continuous latent weights from w / alpha (clamped to [-3, 3]) so
                # weights near the +/-0.5 quantization boundaries adapt first while high-confidence
                # weights remain anchored, avoiding the overfitting of integer-initialized sign steps.
                inv = torch.where(a > 0, 1.0 / a, torch.zeros_like(a))
                latent = torch.clamp(w * inv[..., None], -3.0, 3.0)
                mask = (t_i8 != 0) if trit_freeze_zeros else None
                if mask is not None:
                    latent = torch.where(mask, latent, torch.zeros_like(latent))
                self.trit_float[mod] = torch.nn.Parameter(latent.float().contiguous())
                self.trit_mask[mod] = mask
            self.log_alpha[mod] = torch.nn.Parameter(torch.log(a.clamp_min(1e-8)).contiguous())

    def weights_bf16(self, mod):
        if self.trit_float is not None:
            return _TernaryScaleBF16STE.apply(self.trit_float[mod], self.log_alpha[mod], self.trit_mask[mod])
        return _TernaryScaleBF16STE.apply(getattr(self, "T_" + mod), self.log_alpha[mod], None)

    def forward(self, x):
        x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
        g = F.linear(x_bf16, self.weights_bf16("gate_proj"))
        u = F.linear(x_bf16, self.weights_bf16("up_proj"))
        h = F.silu(g.float()) * u.float()
        return F.linear(h.to(torch.bfloat16), self.weights_bf16("down_proj")).float()


def eval_mse(net, x, y, params=None, alpha_override=None):
    with torch.no_grad():
        if params is None:
            pred = net(x)
        else:
            def mm(a, w):
                return (a.to(torch.bfloat16) @ w.to(torch.bfloat16).T).float()
            wg = params["gate_proj"][0].float() * params["gate_proj"][1][..., None]
            wu = params["up_proj"][0].float() * params["up_proj"][1][..., None]
            wd = params["down_proj"][0].float() * params["down_proj"][1][..., None]
            g = mm(x, wg.reshape(wg.shape[0], -1))
            u = mm(x, wu.reshape(wu.shape[0], -1))
            h = F.silu(g) * u
            pred = mm(h, wd.reshape(wd.shape[0], -1))
        return float(((pred - y) ** 2).mean().item()), float(((pred - y) ** 2).sum().item() / (y ** 2).sum().item())


def write_projection(files, name, T, alpha16):
    N, G, _ = T.shape
    codes = (T.clamp(-1, 1).round().to(torch.int8).cpu().numpy() + 1).astype(np.uint8).reshape(-1, 256)
    packed = q.encode_base3(codes)
    scale_bytes = alpha16.cpu().numpy().astype(np.float16).view(np.uint8).reshape(-1, 2)
    blocks = np.concatenate([packed, scale_bytes], axis=1).reshape(N, G * 53)
    for path, offset in files[name]:
        with open(path, "r+b") as f:
            f.seek(offset)
            f.write(blocks.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-text", required=True)
    ap.add_argument("--src-vl", default=None, help="optional VL GGUF source (omit for text-only output)")
    ap.add_argument("--out-text", required=True)
    ap.add_argument("--out-vl", default=None, help="optional VL GGUF output (required if --src-vl is set)")
    ap.add_argument("--imatrix", required=True)
    ap.add_argument("--calib-dir", default=os.path.join(WORK_DIR, "calib_official"))
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    ap.add_argument("--grad-clip", type=float, default=0.0)
    ap.add_argument("--train-tokens", type=int, default=1536)
    ap.add_argument("--layers", default="0-51")
    ap.add_argument("--recompute-trits", action="store_true")
    ap.add_argument("--auto-recompute-trits", action="store_true",
                    help="recompute trits after training and keep them only if validation MSE improves")
    ap.add_argument("--trit-ste", action="store_true",
                    help="also update continuous latent ternary weights with straight-through Adam")
    ap.add_argument("--trit-lr", type=float, default=5e-3,
                    help="learning rate for --trit-ste latent weight updates")
    ap.add_argument("--trit-freeze-zeros", action="store_true",
                    help="with --trit-ste, keep originally zero trits fixed")
    ap.add_argument("--skip-copy", action="store_true")
    args = ap.parse_args()
    if args.auto_recompute_trits:
        args.recompute_trits = True
    if bool(args.src_vl) != bool(args.out_vl) and not (args.skip_copy and args.out_vl):
        ap.error("--src-vl and --out-vl must be specified together (unless --skip-copy with --out-vl)")

    l0, l1 = [int(x) for x in args.layers.split("-")]
    torch.cuda.set_device(0)
    imatrix = load_imatrix(args.imatrix)

    out_paths = [args.out_text] + ([args.out_vl] if args.out_vl else [])
    copy_pairs = [(args.src_text, args.out_text)] + ([(args.src_vl, args.out_vl)] if args.src_vl and args.out_vl else [])

    t0 = time.time()
    if not args.skip_copy:
        print(f"copying GGUF(s) ...", flush=True)
        for src, dst in copy_pairs:
            os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
            if os.path.exists(dst):
                os.remove(dst)
            shutil.copyfile(src, dst)
        print(f"copied in {time.time()-t0:.1f}s", flush=True)

    files = {}
    for path in out_paths:
        with open(path, "rb") as f:
            hdr = q.parse_gguf_header(f.read(16 * 1024 * 1024))
        for inf in hdr["infos"]:
            if inf["name"].startswith("blk.") and (".ffn_gate.weight" in inf["name"] or ".ffn_up.weight" in inf["name"] or ".ffn_down.weight" in inf["name"]):
                files.setdefault(inf["name"], []).append((path, hdr["data_start"] + inf["offset"]))

    shards = q.Shards()
    init_vas, final_vas = [], []
    total_flips, total_trits = 0, 0
    for layer in range(l0, l1 + 1):
        tl = time.time()
        params = {}
        for mod in ("gate_proj", "up_proj", "down_proj"):
            key = f"blk.{layer}.ffn_{ {'gate_proj':'gate','up_proj':'up','down_proj':'down'}[mod] }.weight"
            params[mod] = load_proj_gpu(shards, layer, mod, imatrix[key])
        hidden_size = params["gate_proj"][0].shape[1] * 256
        out_size = params["down_proj"][0].shape[0]
        x_all = np.fromfile(os.path.join(args.calib_dir, f"ffn_norm-{layer}.bin"), dtype=np.float32).reshape(-1, hidden_size)
        y_all = np.fromfile(os.path.join(args.calib_dir, f"ffn_out-{layer}.bin"), dtype=np.float32).reshape(-1, out_size)
        ntr = args.train_tokens
        if ntr <= 0 or ntr >= len(x_all):
            raise ValueError(f"train-tokens ({ntr}) must be in (0, {len(x_all)})")
        x_tr = torch.from_numpy(x_all[:ntr].copy()).cuda().to(torch.bfloat16)
        y_tr = torch.from_numpy(y_all[:ntr].copy()).cuda()
        x_va = torch.from_numpy(x_all[ntr:].copy()).cuda().to(torch.bfloat16)
        y_va = torch.from_numpy(y_all[ntr:].copy()).cuda()
        net = LayerFFN(params, trit_ste=args.trit_ste, trit_freeze_zeros=args.trit_freeze_zeros).cuda()
        if args.trit_ste:
            for mod in params:
                T, a, w = params[mod]
                params[mod] = (T.round().to(torch.int8), a, w)
        init_va = eval_mse(net, x_va, y_va)
        param_groups = [{"params": list(net.log_alpha.parameters()), "lr": args.lr}]
        if args.trit_ste:
            param_groups.append({"params": list(net.trit_float.parameters()), "lr": args.trit_lr})
        opt = torch.optim.Adam(param_groups)
        scheduler = None
        if args.lr_schedule == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.steps), eta_min=min(args.lr, args.trit_lr if args.trit_ste else args.lr) * 0.05)
        for step in range(args.steps):
            net.zero_grad(set_to_none=True)
            pred = net(x_tr)
            loss = ((pred - y_tr) ** 2).mean()
            loss.backward()
            if args.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
            opt.step()
            if args.trit_ste:
                with torch.no_grad():
                    for mod, p in net.trit_float.items():
                        p.clamp_(-3.0, 3.0)
                        if args.trit_freeze_zeros and net.trit_mask[mod] is not None:
                            p.mul_(net.trit_mask[mod])
            if scheduler is not None:
                scheduler.step()
        final_va = eval_mse(net, x_va, y_va)

        learned_params = {}
        out_params = {}
        layer_flips = 0
        layer_trits = 0
        for mod in ("gate_proj", "up_proj", "down_proj"):
            T0, _, w = params[mod]
            a16 = torch.exp(net.log_alpha[mod]).detach().half().float()
            if args.trit_ste:
                T = torch.clamp(torch.round(net.trit_float[mod].detach()), -1.0, 1.0)
                if args.trit_freeze_zeros and net.trit_mask[mod] is not None:
                    T.mul_(net.trit_mask[mod])
                layer_flips += int((T.to(torch.int8) != getattr(net, "T_" + mod)).sum().item())
                layer_trits += T.numel()
            else:
                T = T0
            learned_params[mod] = (T, a16, w)
            if args.recompute_trits:
                inv = torch.where(a16 > 0, 1.0 / a16, torch.zeros_like(a16))
                T_new = torch.clamp(torch.round(w * inv[..., None]), -1.0, 1.0)
                T = T_new
            out_params[mod] = (T, a16, w)
        use_recomputed = args.recompute_trits
        if args.recompute_trits:
            rv = eval_mse(net, x_va, y_va, params=out_params)
            if args.auto_recompute_trits and rv[1] >= final_va[1]:
                use_recomputed = False
                rv = final_va
                out_params = learned_params
        else:
            rv = final_va

        for mod in ("gate_proj", "up_proj", "down_proj"):
            key = f"blk.{layer}.ffn_{ {'gate_proj':'gate','up_proj':'up','down_proj':'down'}[mod] }.weight"
            write_projection(files, key, out_params[mod][0], out_params[mod][1])
        init_vas.append(init_va[1])
        final_vas.append(rv[1])
        total_flips += layer_flips
        total_trits += layer_trits
        flip_msg = f" flips={100.0 * layer_flips / layer_trits:.2f}%" if args.trit_ste and layer_trits else ""
        print(
            f"layer {layer:2d}: val rel {init_va[1]:.4f} -> {final_va[1]:.4f}"
            + (f" (recomputed {rv[1]:.4f}, used={use_recomputed})" if args.recompute_trits else "")
            + flip_msg
            + f"  {time.time()-tl:.1f}s",
            flush=True,
        )
        del params, learned_params, out_params, net, x_tr, y_tr, x_va, y_va, x_all, y_all
        torch.cuda.empty_cache()
    shards.close()
    flip_sum = f", total_flips={100.0 * total_flips / total_trits:.2f}%" if args.trit_ste and total_trits else ""
    print(f"all done in {time.time()-t0:.1f}s (mean val rel {np.mean(init_vas):.4f} -> {np.mean(final_vas):.4f}{flip_sum})", flush=True)


if __name__ == "__main__":
    main()
