#!/usr/bin/env python3
"""Layer-wise QAT of ternary FFN weights, scales, and norms for all 52 layers."""
import argparse
import importlib.util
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

POST_NORM_EPS = 1e-8


def parse_layers(spec_str):
    layers = []
    for part in spec_str.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            lo, hi = int(a), int(b)
            if lo > hi:
                raise ValueError(f"Invalid layer range: {part}")
            layers.extend(range(lo, hi + 1))
        else:
            layers.append(int(part))
    if not layers:
        raise ValueError(f"Empty --layers specification: {spec_str!r}")
    return sorted(set(layers))


def apply_post_norm(y, w_post):
    rms = torch.rsqrt((y * y).mean(dim=-1, keepdim=True) + POST_NORM_EPS)
    return y * rms * w_post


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


def read_f32_tensor(path, hdr, name):
    inf = next(x for x in hdr["infos"] if x["name"] == name)
    if inf["type"] != 0:
        raise ValueError(f"Expected F32 tensor for {name}, got type {inf['type']}")
    n = 1
    for d in inf["dims"]:
        n *= d
    with open(path, "rb") as f:
        f.seek(hdr["data_start"] + inf["offset"])
        return np.frombuffer(f.read(n * 4), dtype=np.float32).copy()


def write_f32_tensor(files, name, vec):
    arr = vec.detach().float().cpu().numpy().astype(np.float32)
    raw = arr.tobytes()
    for path, offset in files[name]:
        with open(path, "r+b") as f:
            f.seek(offset)
            f.write(raw)


def load_raw_proj_gpu(shards, layer, mod):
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
    return w


def quantize_ternary_gpu(w, s=None):
    N, G, B = w.shape
    aw = w.abs()
    if s is None:
        alpha = aw.mean(dim=-1)
        sw = None
    else:
        sw = s.to(device=w.device, dtype=torch.float32) if isinstance(s, torch.Tensor) else torch.from_numpy(s.astype(np.float32)).cuda()
        sw = sw.view(1, G, B)
        alpha = (aw * sw).sum(dim=-1) / sw.sum(dim=-1).clamp_min(1e-12)
    for _ in range(3):
        inv = torch.where(alpha > 0, 1.0 / alpha, torch.zeros_like(alpha))
        t = torch.clamp(torch.round(w * inv[..., None]), -1.0, 1.0)
        mask = t != 0
        if sw is None:
            num = torch.where(mask, aw, torch.zeros_like(aw)).sum(dim=-1)
            den = mask.sum(dim=-1).float()
        else:
            num = (torch.where(mask, aw, torch.zeros_like(aw)) * sw).sum(dim=-1)
            den = (mask.float() * sw).sum(dim=-1)
        alpha = torch.where(den > 0, num / den, torch.zeros_like(alpha))
    a16 = alpha.half().float()
    inv = torch.where(a16 > 0, 1.0 / a16, torch.zeros_like(a16))
    t = torch.clamp(torch.round(w * inv[..., None]), -1.0, 1.0).contiguous()
    return t, a16.contiguous()


def load_proj_gpu(shards, layer, mod, s=None):
    w = load_raw_proj_gpu(shards, layer, mod)
    t, a16 = quantize_ternary_gpu(w, s)
    return t, a16, w


def quantize_ternary_gptq_gpu(w, X, damp_ratio=0.01, block_size=256):
    """Block-Cholesky GPTQ-aware ternary initialization on [N, G, 256] weights using input activations X [T, K]."""
    N, G, B = w.shape
    assert B == block_size
    K = G * B
    Xf = X.float()
    H = (Xf.T @ Xf) / float(Xf.shape[0])
    diag = torch.diag(H)
    damp = damp_ratio * diag.mean().clamp_min(1e-8)
    H.diagonal().add_(damp)
    # Per-group 256x256 inverse Cholesky for fast, stable within-block error compensation
    W = w.reshape(N, K).float().clone()
    T_out = torch.empty((N, G, B), dtype=torch.float32, device=w.device)
    A_out = torch.empty((N, G), dtype=torch.float32, device=w.device)
    for g in range(G):
        c0 = g * B
        c1 = c0 + B
        Hg = H[c0:c1, c0:c1]
        Wg = W[:, c0:c1].clone()
        diag_g = torch.diag(Hg).clamp_min(1e-8)
        # Initialize group scale with Hessian-diagonal weighting
        _, alpha = quantize_ternary_gpu(Wg.unsqueeze(1), diag_g)
        alpha = alpha.squeeze(1)
        inv_a = torch.where(alpha > 0, 1.0 / alpha, torch.zeros_like(alpha))
        try:
            L = torch.linalg.cholesky(Hg)
            Hinv = torch.cholesky_inverse(L)
            Hinv_U = torch.linalg.cholesky(Hinv, upper=True)
        except RuntimeError:
            t_fb, a_fb = quantize_ternary_gpu(Wg.unsqueeze(1), diag_g)
            T_out[:, g, :] = t_fb.squeeze(1)
            A_out[:, g] = a_fb.squeeze(1)
            continue
        Tg = torch.empty_like(Wg)
        for j in range(B):
            wj = Wg[:, j]
            q_trit = torch.clamp(torch.round(wj * inv_a), -1.0, 1.0)
            Tg[:, j] = q_trit
            err = (wj - q_trit * alpha) / Hinv_U[j, j].clamp_min(1e-8)
            if j + 1 < B:
                Wg[:, j + 1:] -= err[:, None] * Hinv_U[j, j + 1:][None, :]
        # Re-fit optimal FP16 scale under Hessian diagonal for the GPTQ-chosen trits
        aw = w[:, g, :].abs()
        mask = Tg != 0
        num = (torch.where(mask, aw, torch.zeros_like(aw)) * diag_g[None, :]).sum(dim=-1)
        den = (mask.float() * diag_g[None, :]).sum(dim=-1)
        alpha_new = torch.where(den > 0, num / den, torch.zeros_like(alpha)).half().float()
        T_out[:, g, :] = Tg
        A_out[:, g] = alpha_new
    return T_out.contiguous(), A_out.contiguous()


def compute_smooth_in_scale(x_tr_f, w_gate, w_up, power):
    hidden = x_tr_f.shape[-1]
    if power <= 0.0:
        return torch.ones(hidden, device=x_tr_f.device, dtype=torch.float32)
    act_rms = torch.sqrt((x_tr_f.float() ** 2).mean(dim=0)).clamp_min(1e-5)
    w_mag = torch.maximum(
        w_gate.reshape(-1, hidden).abs().mean(dim=0),
        w_up.reshape(-1, hidden).abs().mean(dim=0),
    ).clamp_min(1e-5)
    s_in = (act_rms ** power) / (w_mag ** (1.0 - power))
    s_in = (s_in / s_in.median().clamp_min(1e-5)).clamp(0.1, 10.0)
    return s_in


def select_auto_smooth_in(x_tr_f, x_va_f, y_va_ref, w_gate, w_up, w_down_eval, im_g, im_u, post_w0, use_post_norm, powers=(0.0, 0.1, 0.2, 0.3)):
    """Select the smoothing power in `powers` that minimizes initial validation rel MSE."""
    hidden = x_tr_f.shape[-1]
    best_p = 0.0
    best_rel = float("inf")
    best_tuple = None
    y_norm2 = float((y_va_ref ** 2).sum().item())
    with torch.no_grad():
        for p in powers:
            s_in = compute_smooth_in_scale(x_tr_f, w_gate, w_up, p)
            if p > 0.0:
                wg_s = (w_gate.reshape(-1, hidden) * s_in[None, :]).reshape_as(w_gate)
                wu_s = (w_up.reshape(-1, hidden) * s_in[None, :]).reshape_as(w_up)
                img_s = im_g / (s_in ** 2)
                imu_s = im_u / (s_in ** 2)
            else:
                wg_s, wu_s, img_s, imu_s = w_gate, w_up, im_g, im_u
            tg, ag = quantize_ternary_gpu(wg_s, img_s)
            tu, au = quantize_ternary_gpu(wu_s, imu_s)
            x_v = (x_va_f / s_in[None, :]).to(torch.bfloat16)
            wg_q = (tg * ag[..., None]).reshape(-1, hidden).to(torch.bfloat16)
            wu_q = (tu * au[..., None]).reshape(-1, hidden).to(torch.bfloat16)
            g = F.linear(x_v, wg_q)
            u = F.linear(x_v, wu_q)
            h = (F.silu(g.float()) * u.float()).to(torch.bfloat16)
            pred = F.linear(h, w_down_eval).float()
            if use_post_norm and post_w0 is not None:
                pred = apply_post_norm(pred, post_w0)
            rel = float(((pred - y_va_ref) ** 2).sum().item() / y_norm2)
            if rel < best_rel:
                best_rel = rel
                best_p = p
                best_tuple = (s_in, (tg, ag, wg_s), (tu, au, wu_s))
            del x_v, wg_q, wu_q, g, u, h, pred
    return best_p, best_tuple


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
    def __init__(self, params, trit_ste=False, trit_freeze_zeros=False, inv_s_init=None, post_w_init=None, train_in_norm=False, train_post_norm=False):
        super().__init__()
        self.trit_freeze_zeros = trit_freeze_zeros
        self.log_alpha = torch.nn.ParameterDict()
        self.trit_float = torch.nn.ParameterDict() if trit_ste else None
        self.trit_mask = {}
        for mod, (T, a, w) in params.items():
            t_i8 = T.round().to(torch.int8).contiguous()
            self.register_buffer("T_" + mod, t_i8)
            if trit_ste:
                inv = torch.where(a > 0, 1.0 / a, torch.zeros_like(a))
                latent = torch.clamp(w * inv[..., None], -3.0, 3.0)
                mask = (t_i8 != 0) if trit_freeze_zeros else None
                if mask is not None:
                    latent = torch.where(mask, latent, torch.zeros_like(latent))
                self.trit_float[mod] = torch.nn.Parameter(latent.float().contiguous())
                self.trit_mask[mod] = mask
            self.log_alpha[mod] = torch.nn.Parameter(torch.log(a.clamp_min(1e-8)).contiguous())

        self.inv_s = None
        if inv_s_init is not None:
            self.inv_s = torch.nn.Parameter(inv_s_init.float().clone().contiguous(), requires_grad=train_in_norm)
        self.post_w = None
        if post_w_init is not None:
            self.post_w = torch.nn.Parameter(post_w_init.float().clone().contiguous(), requires_grad=train_post_norm)

    def weights_bf16(self, mod, frozen_trits=None):
        if frozen_trits is not None:
            return _TernaryScaleBF16STE.apply(frozen_trits[mod], self.log_alpha[mod], None)
        if self.trit_float is not None:
            return _TernaryScaleBF16STE.apply(self.trit_float[mod], self.log_alpha[mod], self.trit_mask[mod])
        return _TernaryScaleBF16STE.apply(getattr(self, "T_" + mod), self.log_alpha[mod], None)

    def forward(self, x, frozen_trits=None):
        if self.inv_s is not None:
            x_bf16 = (x.float() * self.inv_s[None, :]).to(torch.bfloat16)
        else:
            x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
        g = F.linear(x_bf16, self.weights_bf16("gate_proj", frozen_trits))
        u = F.linear(x_bf16, self.weights_bf16("up_proj", frozen_trits))
        h = F.silu(g.float()) * u.float()
        return F.linear(h.to(torch.bfloat16), self.weights_bf16("down_proj", frozen_trits)).float()


def eval_mse(net, x, y, params=None, y_pn=None, frozen_trits=None):
    with torch.no_grad():
        if params is None:
            pred = net(x, frozen_trits=frozen_trits)
        else:
            def mm(a, w):
                return (a.to(torch.bfloat16) @ w.to(torch.bfloat16).T).float()
            x_in = (x.float() * net.inv_s[None, :]) if net.inv_s is not None else x
            wg = params["gate_proj"][0].float() * params["gate_proj"][1][..., None]
            wu = params["up_proj"][0].float() * params["up_proj"][1][..., None]
            wd = params["down_proj"][0].float() * params["down_proj"][1][..., None]
            g = mm(x_in, wg.reshape(wg.shape[0], -1))
            u = mm(x_in, wu.reshape(wu.shape[0], -1))
            h = F.silu(g) * u
            pred = mm(h, wd.reshape(wd.shape[0], -1))
        raw_mse = float(((pred - y) ** 2).mean().item())
        raw_rel = float(((pred - y) ** 2).sum().item() / (y ** 2).sum().item())
        if y_pn is not None and net.post_w is not None:
            pn = apply_post_norm(pred, net.post_w)
            pn_rel = float(((pn - y_pn) ** 2).sum().item() / (y_pn ** 2).sum().item())
            return raw_mse, raw_rel, pn_rel
        return raw_mse, raw_rel, None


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


def make_minibatch_indices(ntr, batch_size, step, perm_state, gen):
    if batch_size <= 0 or batch_size >= ntr:
        return None
    if perm_state["perm"] is None or perm_state["pos"] + batch_size > ntr:
        perm_state["perm"] = torch.randperm(ntr, generator=gen, device="cpu").cuda()
        perm_state["pos"] = 0
    pos = perm_state["pos"]
    perm_state["pos"] = pos + batch_size
    return perm_state["perm"][pos:pos + batch_size]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-text", required=True)
    ap.add_argument("--src-vl", default=None, help="optional VL GGUF source (omit for text-only output)")
    ap.add_argument("--out-text", required=True)
    ap.add_argument("--out-vl", default=None, help="optional VL GGUF output (required if --src-vl is set)")
    ap.add_argument("--imatrix", required=True)
    ap.add_argument("--calib-dir", default=os.path.join(WORK_DIR, "calib_official"))
    ap.add_argument("--calib-x-dir", default=None, help="optional directory for ffn_norm-L.bin inputs (for sequential error-propagating calibration)")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=0, help="minibatch size per step (0 = full batch)")
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    ap.add_argument("--grad-clip", type=float, default=0.0)
    ap.add_argument("--split-grad-clip", action="store_true", help="clip grad norm separately per parameter group")
    ap.add_argument("--train-tokens", type=int, default=1536)
    ap.add_argument("--layers", default="0-51", help="comma-separated layer indices/ranges, e.g. 0-51 or 0-12")
    ap.add_argument("--recompute-trits", action="store_true")
    ap.add_argument("--auto-recompute-trits", action="store_true",
                    help="recompute trits after training and keep them only if validation MSE improves")
    ap.add_argument("--trit-ste", action="store_true",
                    help="also update continuous latent ternary weights with straight-through Adam")
    ap.add_argument("--trit-lr", type=float, default=5e-3,
                    help="learning rate for --trit-ste latent weight updates")
    ap.add_argument("--trit-freeze-zeros", action="store_true",
                    help="with --trit-ste, keep originally zero trits fixed")
    ap.add_argument("--post-norm-loss", action="store_true",
                    help="optimize MSE in post_ffw_norm(ffn_out) residual space")
    ap.add_argument("--train-norms", action="store_true",
                    help="jointly optimize F32 ffn_norm.weight (keeps post_ffw_norm fixed to avoid MSE shrinkage)")
    ap.add_argument("--train-post-norm", action="store_true",
                    help="also optimize post_ffw_norm.weight (experimental; can shrink residual scales)")
    ap.add_argument("--norm-lr", type=float, default=5e-3, help="learning rate for --train-norms")
    ap.add_argument("--auto-smooth-in", action="store_true",
                    help="select per-layer AWQ/SmoothQuant input smoothing power in --smooth-powers minimizing initial val MSE")
    ap.add_argument("--smooth-powers", default="0.0,0.1,0.2,0.3",
                    help="comma-separated smoothing powers for --auto-smooth-in (default: 0.0,0.1,0.2,0.3)")
    ap.add_argument("--gptq-init", action="store_true",
                    help="use block-Cholesky GPTQ-aware ternary initialization before QAT")
    ap.add_argument("--best-val-every", type=int, default=0,
                    help="evaluate validation every N steps and restore best checkpoint (0 = disabled)")
    ap.add_argument("--polish-steps", type=int, default=0,
                    help="Stage 2 scale/norm polish steps with frozen trits (kept only if val improves)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-copy", action="store_true")
    args = ap.parse_args()
    if args.auto_recompute_trits:
        args.recompute_trits = True
    if bool(args.src_vl) != bool(args.out_vl) and not (args.skip_copy and args.out_vl):
        ap.error("--src-vl and --out-vl must be specified together (unless --skip-copy with --out-vl)")

    layer_list = parse_layers(args.layers)
    calib_x_dir = args.calib_x_dir or args.calib_dir
    torch.cuda.set_device(0)
    imatrix = load_imatrix(args.imatrix)

    out_paths = [args.out_text] + ([args.out_vl] if args.out_vl else [])
    copy_pairs = [(args.src_text, args.out_text)] + ([(args.src_vl, args.out_vl)] if args.src_vl and args.out_vl else [])

    t0 = time.time()
    if not args.skip_copy:
        print("copying GGUF(s) ...", flush=True)
        for src, dst in copy_pairs:
            os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
            if os.path.exists(dst):
                os.remove(dst)
            shutil.copyfile(src, dst)
        print(f"copied in {time.time()-t0:.1f}s", flush=True)

    files = {}
    hdr_out = None
    for path in out_paths:
        with open(path, "rb") as f:
            hdr = q.parse_gguf_header(f.read(16 * 1024 * 1024))
        if hdr_out is None:
            hdr_out = hdr
        for inf in hdr["infos"]:
            n = inf["name"]
            if n.startswith("blk.") and (
                ".ffn_gate.weight" in n
                or ".ffn_up.weight" in n
                or ".ffn_down.weight" in n
                or n.endswith(".ffn_norm.weight")
                or n.endswith(".post_ffw_norm.weight")
            ):
                files.setdefault(n, []).append((path, hdr["data_start"] + inf["offset"]))

    with open(args.src_text, "rb") as f:
        hdr_src = q.parse_gguf_header(f.read(16 * 1024 * 1024))

    need_norms = args.post_norm_loss or args.train_norms or args.train_post_norm or args.auto_smooth_in
    shards = q.Shards()
    init_vas, final_vas = [], []
    init_pns, final_pns = [], []
    total_flips, total_trits = 0, 0
    gen = torch.Generator(device="cpu").manual_seed(args.seed)

    for layer in layer_list:
        tl = time.time()
        w_gate_raw = load_raw_proj_gpu(shards, layer, "gate_proj")
        w_up_raw = load_raw_proj_gpu(shards, layer, "up_proj")
        w_down_raw = load_raw_proj_gpu(shards, layer, "down_proj")
        hidden_size = w_gate_raw.shape[1] * 256
        out_size = w_down_raw.shape[0]

        im_g = torch.from_numpy(imatrix[f"blk.{layer}.ffn_gate.weight"].astype(np.float32)).cuda()
        im_u = torch.from_numpy(imatrix[f"blk.{layer}.ffn_up.weight"].astype(np.float32)).cuda()
        im_d = torch.from_numpy(imatrix[f"blk.{layer}.ffn_down.weight"].astype(np.float32)).cuda()

        x_all = np.fromfile(os.path.join(calib_x_dir, f"ffn_norm-{layer}.bin"), dtype=np.float32).reshape(-1, hidden_size)
        y_all = np.fromfile(os.path.join(args.calib_dir, f"ffn_out-{layer}.bin"), dtype=np.float32).reshape(-1, out_size)
        ntr = args.train_tokens
        if ntr <= 0 or ntr >= len(x_all) or ntr >= len(y_all):
            raise ValueError(f"train-tokens ({ntr}) must be in (0, min({len(x_all)}, {len(y_all)}))")
        nval = min(len(x_all), len(y_all)) - ntr

        x_tr_f = torch.from_numpy(x_all[:ntr].copy()).cuda()
        y_tr = torch.from_numpy(y_all[:ntr].copy()).cuda()
        x_va_f = torch.from_numpy(x_all[ntr:ntr + nval].copy()).cuda()
        y_va = torch.from_numpy(y_all[ntr:ntr + nval].copy()).cuda()

        ffn_norm_orig = None
        post_w0 = None
        y_tr_pn = None
        y_va_pn = None
        if need_norms:
            # Read current ffn_norm from out-text (matches calib_x_dir generation) and teacher post_ffw_norm from src-text.
            ffn_norm_orig = torch.from_numpy(read_f32_tensor(args.out_text, hdr_out, f"blk.{layer}.ffn_norm.weight")).cuda()
            post_w0 = torch.from_numpy(read_f32_tensor(args.src_text, hdr_src, f"blk.{layer}.post_ffw_norm.weight")).cuda()
            y_tr_pn = apply_post_norm(y_tr, post_w0)
            y_va_pn = apply_post_norm(y_va, post_w0)

        smooth_powers = tuple(float(x) for x in args.smooth_powers.split(",") if x.strip())
        if args.gptq_init:
            # down_proj GPTQ init uses FFN hidden activations approximated from teacher gate/up
            td, ad = quantize_ternary_gpu(w_down_raw, im_d)
        else:
            td, ad = quantize_ternary_gpu(w_down_raw, im_d)
        smooth_p = 0.0
        inv_s_init = None
        if args.auto_smooth_in:
            wd_eval = (td * ad[..., None]).reshape(out_size, -1).to(torch.bfloat16)
            y_ref = y_va_pn if args.post_norm_loss else y_va
            smooth_p, (s_in, g_tup, u_tup) = select_auto_smooth_in(
                x_tr_f, x_va_f, y_ref, w_gate_raw, w_up_raw, wd_eval, im_g, im_u, post_w0, args.post_norm_loss,
                powers=smooth_powers,
            )
            del wd_eval
            inv_s_init = 1.0 / s_in
            if args.gptq_init:
                x_tr_s = x_tr_f / s_in[None, :]
                tg, ag = quantize_ternary_gptq_gpu(g_tup[2], x_tr_s)
                tu, au = quantize_ternary_gptq_gpu(u_tup[2], x_tr_s)
                g_tup = (tg, ag, g_tup[2])
                u_tup = (tu, au, u_tup[2])
                with torch.no_grad():
                    hg = F.silu(F.linear(x_tr_s.to(torch.bfloat16), (tg * ag[..., None]).reshape(-1, hidden_size).to(torch.bfloat16)).float())
                    hu = F.linear(x_tr_s.to(torch.bfloat16), (tu * au[..., None]).reshape(-1, hidden_size).to(torch.bfloat16)).float()
                    h_tr = hg * hu
                td, ad = quantize_ternary_gptq_gpu(w_down_raw, h_tr)
                del x_tr_s, hg, hu, h_tr
            params = {"gate_proj": g_tup, "up_proj": u_tup, "down_proj": (td, ad, w_down_raw)}
        else:
            if args.gptq_init:
                tg, ag = quantize_ternary_gptq_gpu(w_gate_raw, x_tr_f)
                tu, au = quantize_ternary_gptq_gpu(w_up_raw, x_tr_f)
                with torch.no_grad():
                    hg = F.silu(F.linear(x_tr_f.to(torch.bfloat16), (tg * ag[..., None]).reshape(-1, hidden_size).to(torch.bfloat16)).float())
                    hu = F.linear(x_tr_f.to(torch.bfloat16), (tu * au[..., None]).reshape(-1, hidden_size).to(torch.bfloat16)).float()
                    h_tr = hg * hu
                td, ad = quantize_ternary_gptq_gpu(w_down_raw, h_tr)
                del hg, hu, h_tr
            else:
                tg, ag = quantize_ternary_gpu(w_gate_raw, im_g)
                tu, au = quantize_ternary_gpu(w_up_raw, im_u)
            if args.train_norms:
                inv_s_init = torch.ones(hidden_size, device="cuda", dtype=torch.float32)
            params = {"gate_proj": (tg, ag, w_gate_raw), "up_proj": (tu, au, w_up_raw), "down_proj": (td, ad, w_down_raw)}
        del w_gate_raw, w_up_raw, w_down_raw

        x_tr_in = x_tr_f if (inv_s_init is not None) else x_tr_f.to(torch.bfloat16)
        x_va_in = x_va_f if (inv_s_init is not None) else x_va_f.to(torch.bfloat16)

        net = LayerFFN(
            params,
            trit_ste=args.trit_ste,
            trit_freeze_zeros=args.trit_freeze_zeros,
            inv_s_init=inv_s_init,
            post_w_init=post_w0 if need_norms else None,
            train_in_norm=args.train_norms,
            train_post_norm=args.train_post_norm and args.post_norm_loss,
        ).cuda()
        if args.trit_ste:
            for mod in params:
                T, a, w = params[mod]
                params[mod] = (T.round().to(torch.int8), a, w)

        init_va = eval_mse(net, x_va_in, y_va, y_pn=y_va_pn)
        param_groups = [{"params": list(net.log_alpha.parameters()), "lr": args.lr}]
        if args.trit_ste:
            param_groups.append({"params": list(net.trit_float.parameters()), "lr": args.trit_lr})
        if net.inv_s is not None and net.inv_s.requires_grad:
            param_groups.append({"params": [net.inv_s], "lr": args.norm_lr})
        if net.post_w is not None and net.post_w.requires_grad:
            param_groups.append({"params": [net.post_w], "lr": args.norm_lr})
        opt = torch.optim.Adam(param_groups)
        scheduler = None
        if args.lr_schedule == "cosine":
            min_lr = min(g["lr"] for g in param_groups)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.steps), eta_min=min_lr * 0.05)

        def metric_of(ev):
            return ev[2] if (args.post_norm_loss and ev[2] is not None) else ev[1]

        best_metric = metric_of(init_va)
        best_snap = None
        if args.best_val_every > 0:
            best_snap = (
                {m: getattr(net, "T_" + m).clone() for m in ("gate_proj", "up_proj", "down_proj")},
                {m: net.log_alpha[m].detach().clone() for m in ("gate_proj", "up_proj", "down_proj")},
                net.inv_s.detach().clone() if net.inv_s is not None else None,
                net.post_w.detach().clone() if net.post_w is not None else None,
            )

        perm_state = {"perm": None, "pos": 0}
        for step in range(args.steps):
            net.zero_grad(set_to_none=True)
            idx = make_minibatch_indices(ntr, args.batch_size, step, perm_state, gen)
            xb = x_tr_in[idx] if idx is not None else x_tr_in
            pred = net(xb)
            if args.post_norm_loss:
                yb = y_tr_pn[idx] if idx is not None else y_tr_pn
                loss = ((apply_post_norm(pred, net.post_w) - yb) ** 2).mean()
            else:
                yb = y_tr[idx] if idx is not None else y_tr
                loss = ((pred - yb) ** 2).mean()
            loss.backward()
            if args.grad_clip > 0.0:
                if args.split_grad_clip:
                    for g in param_groups:
                        torch.nn.utils.clip_grad_norm_(g["params"], args.grad_clip)
                else:
                    torch.nn.utils.clip_grad_norm_(net.parameters(), args.grad_clip)
            opt.step()
            with torch.no_grad():
                if args.trit_ste:
                    for mod, p in net.trit_float.items():
                        p.clamp_(-3.0, 3.0)
                        if args.trit_freeze_zeros and net.trit_mask[mod] is not None:
                            p.mul_(net.trit_mask[mod])
                if net.inv_s is not None and net.inv_s.requires_grad:
                    net.inv_s.clamp_(0.05, 20.0)
                if net.post_w is not None and net.post_w.requires_grad:
                    net.post_w.clamp_(1e-3, 50.0)
            if scheduler is not None:
                scheduler.step()
            if args.best_val_every > 0 and ((step + 1) % args.best_val_every == 0 or step == args.steps - 1):
                cur_ev = eval_mse(net, x_va_in, y_va, y_pn=y_va_pn)
                cur_m = metric_of(cur_ev)
                if cur_m < best_metric:
                    best_metric = cur_m
                    if args.trit_ste:
                        snap_t = {}
                        for m in ("gate_proj", "up_proj", "down_proj"):
                            tq = torch.clamp(torch.round(net.trit_float[m].detach()), -1.0, 1.0)
                            if args.trit_freeze_zeros and net.trit_mask[m] is not None:
                                tq.mul_(net.trit_mask[m])
                            snap_t[m] = tq.to(torch.int8).clone()
                    else:
                        snap_t = {m: getattr(net, "T_" + m).clone() for m in ("gate_proj", "up_proj", "down_proj")}
                    best_snap = (
                        snap_t,
                        {m: net.log_alpha[m].detach().clone() for m in ("gate_proj", "up_proj", "down_proj")},
                        net.inv_s.detach().clone() if net.inv_s is not None else None,
                        net.post_w.detach().clone() if net.post_w is not None else None,
                    )

        if best_snap is not None:
            frozen_trits, la_s, is_s, pw_s = best_snap
            with torch.no_grad():
                for m in ("gate_proj", "up_proj", "down_proj"):
                    net.log_alpha[m].copy_(la_s[m])
                if net.inv_s is not None and is_s is not None:
                    net.inv_s.copy_(is_s)
                if net.post_w is not None and pw_s is not None:
                    net.post_w.copy_(pw_s)
        else:
            frozen_trits = {}
            for m in ("gate_proj", "up_proj", "down_proj"):
                if args.trit_ste:
                    tq = torch.clamp(torch.round(net.trit_float[m].detach()), -1.0, 1.0)
                    if args.trit_freeze_zeros and net.trit_mask[m] is not None:
                        tq.mul_(net.trit_mask[m])
                    frozen_trits[m] = tq.to(torch.int8)
                else:
                    frozen_trits[m] = getattr(net, "T_" + m)

        final_va = eval_mse(net, x_va_in, y_va, y_pn=y_va_pn, frozen_trits=frozen_trits)

        # Optional Stage 2 scale + norm polish with frozen trits (kept only if val improves)
        if args.polish_steps > 0:
            pre_m = metric_of(final_va)
            pre_la = {m: net.log_alpha[m].detach().clone() for m in ("gate_proj", "up_proj", "down_proj")}
            pre_is = net.inv_s.detach().clone() if net.inv_s is not None else None
            pre_pw = net.post_w.detach().clone() if net.post_w is not None else None
            ppgs = [{"params": list(net.log_alpha.parameters()), "lr": args.lr * 0.5}]
            if net.inv_s is not None and net.inv_s.requires_grad:
                ppgs.append({"params": [net.inv_s], "lr": args.norm_lr * 0.5})
            if net.post_w is not None and net.post_w.requires_grad:
                ppgs.append({"params": [net.post_w], "lr": args.norm_lr * 0.5})
            popt = torch.optim.Adam(ppgs)
            psched = torch.optim.lr_scheduler.CosineAnnealingLR(popt, T_max=args.polish_steps, eta_min=1e-4)
            pperm = {"perm": None, "pos": 0}
            for pstep in range(args.polish_steps):
                popt.zero_grad(set_to_none=True)
                idx = make_minibatch_indices(ntr, args.batch_size, pstep, pperm, gen)
                xb = x_tr_in[idx] if idx is not None else x_tr_in
                pred = net(xb, frozen_trits=frozen_trits)
                if args.post_norm_loss:
                    yb = y_tr_pn[idx] if idx is not None else y_tr_pn
                    loss = ((apply_post_norm(pred, net.post_w) - yb) ** 2).mean()
                else:
                    yb = y_tr[idx] if idx is not None else y_tr
                    loss = ((pred - yb) ** 2).mean()
                loss.backward()
                if args.grad_clip > 0.0:
                    for g in ppgs:
                        torch.nn.utils.clip_grad_norm_(g["params"], args.grad_clip)
                popt.step()
                with torch.no_grad():
                    if net.inv_s is not None and net.inv_s.requires_grad:
                        net.inv_s.clamp_(0.05, 20.0)
                    if net.post_w is not None and net.post_w.requires_grad:
                        net.post_w.clamp_(1e-3, 50.0)
                psched.step()
            pol_va = eval_mse(net, x_va_in, y_va, y_pn=y_va_pn, frozen_trits=frozen_trits)
            if metric_of(pol_va) < pre_m:
                final_va = pol_va
            else:
                with torch.no_grad():
                    for m in ("gate_proj", "up_proj", "down_proj"):
                        net.log_alpha[m].copy_(pre_la[m])
                    if net.inv_s is not None and pre_is is not None:
                        net.inv_s.copy_(pre_is)
                    if net.post_w is not None and pre_pw is not None:
                        net.post_w.copy_(pre_pw)

        learned_params = {}
        out_params = {}
        layer_flips = 0
        layer_trits = 0
        for mod in ("gate_proj", "up_proj", "down_proj"):
            _, _, w = params[mod]
            a16 = torch.exp(net.log_alpha[mod]).detach().half().float()
            T = frozen_trits[mod].float()
            if args.trit_ste:
                layer_flips += int((frozen_trits[mod] != getattr(net, "T_" + mod)).sum().item())
                layer_trits += frozen_trits[mod].numel()
            learned_params[mod] = (T, a16, w)
            if args.recompute_trits:
                inv = torch.where(a16 > 0, 1.0 / a16, torch.zeros_like(a16))
                T_new = torch.clamp(torch.round(w * inv[..., None]), -1.0, 1.0)
                T = T_new
            out_params[mod] = (T, a16, w)

        use_recomputed = args.recompute_trits
        if args.recompute_trits:
            rv = eval_mse(net, x_va_in, y_va, params=out_params, y_pn=y_va_pn)
            if args.auto_recompute_trits and metric_of(rv) >= metric_of(final_va):
                use_recomputed = False
                rv = final_va
                out_params = learned_params
        else:
            rv = final_va

        for mod in ("gate_proj", "up_proj", "down_proj"):
            key = f"blk.{layer}.ffn_{ {'gate_proj':'gate','up_proj':'up','down_proj':'down'}[mod] }.weight"
            write_projection(files, key, out_params[mod][0], out_params[mod][1])
        if net.inv_s is not None and (args.train_norms or smooth_p > 0.0):
            gamma_new = ffn_norm_orig * net.inv_s.detach()
            write_f32_tensor(files, f"blk.{layer}.ffn_norm.weight", gamma_new)
        if net.post_w is not None and net.post_w.requires_grad:
            write_f32_tensor(files, f"blk.{layer}.post_ffw_norm.weight", net.post_w.detach())

        init_vas.append(init_va[1])
        final_vas.append(rv[1])
        if init_va[2] is not None and rv[2] is not None:
            init_pns.append(init_va[2])
            final_pns.append(rv[2])
        total_flips += layer_flips
        total_trits += layer_trits
        flip_msg = f" flips={100.0 * layer_flips / layer_trits:.2f}%" if args.trit_ste and layer_trits else ""
        pn_msg = f" pn {init_va[2]:.4f}->{rv[2]:.4f}" if (init_va[2] is not None and rv[2] is not None) else ""
        sm_msg = f" sm={smooth_p:.2f}" if args.auto_smooth_in else ""
        print(
            f"layer {layer:2d}: val rel {init_va[1]:.4f} -> {final_va[1]:.4f}"
            + pn_msg
            + (f" (recomputed {rv[1]:.4f}, used={use_recomputed})" if args.recompute_trits else "")
            + flip_msg
            + sm_msg
            + f"  {time.time()-tl:.1f}s",
            flush=True,
        )
        del params, learned_params, out_params, frozen_trits, net, x_tr_f, x_va_f, x_tr_in, x_va_in, y_tr, y_va, x_all, y_all
        torch.cuda.empty_cache()

    shards.close()
    flip_sum = f", total_flips={100.0 * total_flips / total_trits:.2f}%" if args.trit_ste and total_trits else ""
    pn_sum = f", mean pn {np.mean(init_pns):.4f} -> {np.mean(final_pns):.4f}" if init_pns else ""
    print(f"all done in {time.time()-t0:.1f}s (mean val rel {np.mean(init_vas):.4f} -> {np.mean(final_vas):.4f}{pn_sum}{flip_sum})", flush=True)


if __name__ == "__main__":
    main()
