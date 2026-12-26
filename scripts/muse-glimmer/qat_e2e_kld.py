#!/usr/bin/env python3
"""End-to-End Logit KLD Distillation (QAT v5) for Muse Glimmer 1.5 30B (Pure 1.58-bit & Hybrid).

Loads a deployed Muse Glimmer GGUF (Pure or Hybrid), keeps all Q4_1 weights and ternary
trits frozen in compressed GPU storage (~12-14 GB VRAM total), and directly minimizes
top-K + tail KL Divergence against official Q4_K teacher logits across all 52 layers
using gradient checkpointing.

Trainable parameters (zero-overhead in existing GGUF format):
  - All TQ1_58 FFN FP16 group scales (log_alpha with FP16 straight-through estimator)
  - All F32 residual/output norms (attn_norm, post_attention_norm, ffn_norm,
    post_ffw_norm, output_norm)
"""
import argparse
import importlib.util
import math
import os
import shutil
import struct
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("qgen", os.path.join(SCRIPT_DIR, "quantize_ffn_ternary_gguf.py"))
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)

GGML_TYPE_F32 = 0
GGML_TYPE_Q4_1 = 3
GGML_TYPE_TQ1_58 = 144

POST_NORM_EPS = 1e-8
TQ1_58_M = 43046721  # 3^16
TQ1_58_LIMB_COUNT = (13, 12, 12, 11, 10, 9, 8, 8, 7, 6, 5, 4, 4, 3, 2, 1)


def read_gguf_kv(path):
    """Read non-tokenizer scalar/array metadata from a GGUF header."""
    def _read_str(b, off):
        n = struct.unpack_from("<Q", b, off)[0]
        off += 8
        return b[off:off + n].decode("utf-8", "replace"), off + n

    def _read_val(b, off, t):
        fmts = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
        if t in fmts:
            sz = struct.calcsize("<" + fmts[t])
            return struct.unpack_from("<" + fmts[t], b, off)[0], off + sz
        if t == 8:
            return _read_str(b, off)
        if t == 9:
            et, ln = struct.unpack_from("<IQ", b, off)
            off += 12
            if et in fmts:
                sz = struct.calcsize("<" + fmts[et])
                if ln <= 1024:
                    vals = list(struct.unpack_from("<" + fmts[et] * ln, b, off))
                else:
                    vals = None
                return vals, off + sz * ln
            vals = []
            for _ in range(ln):
                v, off = _read_val(b, off, et)
                if ln <= 1024:
                    vals.append(v)
            return vals if ln <= 1024 else None, off
        raise ValueError(f"Unsupported GGUF KV type {t}")

    with open(path, "rb") as f:
        b = f.read(16 * 1024 * 1024)
    _, _, _, n_kv = struct.unpack_from("<4sIQQ", b, 0)
    off = 24
    kv = {}
    for _ in range(n_kv):
        k, off = _read_str(b, off)
        t = struct.unpack_from("<I", b, off)[0]
        off += 4
        v, off = _read_val(b, off, t)
        if not k.startswith("tokenizer."):
            kv[k] = v
    return kv


def build_digit4_pack2_lut(device):
    """Map base-3 4-trit integer (0..80) -> 1 byte packing 4 2-bit codes in {0,1,2}."""
    arr = np.empty(81, dtype=np.uint8)
    for i in range(81):
        c = i
        b = 0
        for k in range(4):
            b |= (c % 3) << (2 * k)
            c //= 3
        arr[i] = b
    return torch.from_numpy(arr).to(device)


def build_trit4_bf16_lut(device):
    """Map 2-bit packed byte (0..255) -> 4 BF16 trits in {-1, 0, +1}."""
    arr = np.zeros((256, 4), dtype=np.float32)
    for b in range(256):
        for k in range(4):
            code = (b >> (2 * k)) & 3
            arr[b, k] = float(code - 1) if code <= 2 else 0.0
    return torch.from_numpy(arr).to(device=device, dtype=torch.bfloat16).contiguous()


def decode_tq1_58_raw_gpu(raw_u8_np, N, G, digit4_lut, device):
    """Decode raw TQ1_58 tensor [N, G, 53] uint8 on GPU -> (t_packed [N, G, 64] uint8, alpha_f32 [N, G])."""
    raw = torch.from_numpy(raw_u8_np.reshape(N * G, 53)).to(device)
    M_blk = N * G
    # Extract FP16 scale from last 2 bytes
    scale_bytes = raw[:, 51:53].contiguous()
    alpha = scale_bytes.view(torch.float16).squeeze(-1).float().view(N, G).contiguous()

    # Unpack 51 bytes into 13 uint32 limbs (stored in int64 for exact division)
    qs_pad = torch.zeros((M_blk, 52), dtype=torch.uint8, device=device)
    qs_pad[:, :51] = raw[:, :51]
    limbs = qs_pad.view(torch.int32).to(torch.int64) & 0xFFFFFFFF

    t_packed = torch.empty((M_blk, 64), dtype=torch.uint8, device=device)
    for j in range(16):
        rem = torch.zeros(M_blk, dtype=torch.int64, device=device)
        for k in range(TQ1_58_LIMB_COUNT[j] - 1, -1, -1):
            cur = (rem << 32) | limbs[:, k]
            q_val = torch.div(cur, TQ1_58_M, rounding_mode="trunc")
            limbs[:, k] = q_val
            rem = cur - q_val * TQ1_58_M
        for d in range(4):
            t_packed[:, 4 * j + d] = digit4_lut[rem % 81]
            rem = torch.div(rem, 81, rounding_mode="trunc")

    del raw, qs_pad, limbs
    return t_packed.view(N, G, 64).contiguous(), alpha


class FrozenQ4_1Weight(nn.Module):
    """Stores a GGML Q4_1 matrix [N, K] packed on GPU (~5 bits/weight) and dequantizes on the fly."""

    def __init__(self, raw_u8_np, N, K, device):
        super().__init__()
        assert K % 32 == 0
        nb = K // 32
        arr = raw_u8_np.reshape(N, nb, 20)
        d = np.ascontiguousarray(arr[:, :, 0:2]).view(np.float16).reshape(N, nb, 1)
        m = np.ascontiguousarray(arr[:, :, 2:4]).view(np.float16).reshape(N, nb, 1)
        qs = np.ascontiguousarray(arr[:, :, 4:20])  # [N, nb, 16] uint8
        self.N = N
        self.K = K
        self.register_buffer("d", torch.from_numpy(d).to(device))
        self.register_buffer("m", torch.from_numpy(m).to(device))
        self.register_buffer("qs", torch.from_numpy(qs).to(device))

    def dequant_bf16(self):
        lo = (self.qs & 0x0F).to(torch.bfloat16)
        hi = (self.qs >> 4).to(torch.bfloat16)
        q_val = torch.cat([lo, hi], dim=-1)  # [N, nb, 32]
        w = q_val * self.d.to(torch.bfloat16) + self.m.to(torch.bfloat16)
        return w.reshape(self.N, self.K)

    def forward(self, x_bf16):
        w = self.dequant_bf16()
        return F.linear(x_bf16, w)

    def embed_rows_f32(self, token_ids):
        # token_ids: [T] long on GPU
        qs = self.qs[token_ids]  # [T, nb, 16]
        d = self.d[token_ids].float()
        m = self.m[token_ids].float()
        lo = (qs & 0x0F).float()
        hi = (qs >> 4).float()
        q_val = torch.cat([lo, hi], dim=-1)
        return (q_val * d + m).reshape(token_ids.shape[0], self.K)


class _PackedTernaryScaleBF16STE(torch.autograd.Function):
    """Unpacks 2-bit trits via 256x4 BF16 LUT and applies FP16 scale STE."""

    @staticmethod
    def forward(ctx, t_packed, log_alpha, zero_mask, lut256):
        # t_packed: [N, G, 64] uint8; log_alpha: [N, G] fp32
        N, G, _ = t_packed.shape
        a_f32 = torch.exp(log_alpha)
        a_bf16 = torch.where(zero_mask, a_f32.half(), torch.zeros((), device=a_f32.device, dtype=torch.float16)).to(torch.bfloat16)
        t_bf16 = F.embedding(t_packed.to(torch.int32), lut256).view(N, G, 256)
        w_bf16 = (t_bf16 * a_bf16.unsqueeze(-1)).reshape(N, G * 256)
        ctx.save_for_backward(t_packed, log_alpha, zero_mask, lut256)
        return w_bf16

    @staticmethod
    def backward(ctx, grad_w_bf16):
        t_packed, log_alpha, zero_mask, lut256 = ctx.saved_tensors
        N, G, _ = t_packed.shape
        t_bf16 = F.embedding(t_packed.to(torch.int32), lut256).view(N, G, 256)
        # Dot product per group of 256 in FP32
        gw = grad_w_bf16.view(N, G, 256).float()
        grad_log_alpha = (gw * t_bf16.float()).sum(dim=-1) * torch.exp(log_alpha)
        grad_log_alpha = torch.where(zero_mask, grad_log_alpha, torch.zeros_like(grad_log_alpha))
        return None, grad_log_alpha, None, None


class TrainableTQ1_58Weight(nn.Module):
    """Frozen 2-bit packed ternary trits + trainable FP16-STE per-256-group scale."""

    def __init__(self, t_packed, alpha_f32, lut256):
        super().__init__()
        self.N, self.G, _ = t_packed.shape
        self.K = self.G * 256
        self.register_buffer("t_packed", t_packed)
        self.lut256 = lut256  # shared reference, not duplicated
        # Preserve exact sign/zero handling: all TQ1_58 scales are >= 0; clamp tiny zeros safely
        self.register_buffer("zero_mask", (alpha_f32 > 0).to(torch.bool))
        log_a = torch.log(alpha_f32.clamp_min(1e-8)).contiguous()
        self.log_alpha = nn.Parameter(log_a)

    def forward(self, x_bf16):
        w = _PackedTernaryScaleBF16STE.apply(self.t_packed, self.log_alpha, self.zero_mask, self.lut256)
        return F.linear(x_bf16, w)

    @torch.no_grad()
    def get_alpha_fp16_np(self):
        a = torch.exp(self.log_alpha).half()
        a = torch.where(self.zero_mask, a, torch.zeros_like(a))
        return a.cpu().numpy()


def rms_norm(x, weight=None, eps=1e-5):
    xf = x.float()
    r = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    y = xf * r
    if weight is not None:
        y = y * weight.float()
    return y


def apply_normal_rope(x, cos, sin):
    """GGML_ROPE_TYPE_NORMAL: interleaved pairs (x[..., 0::2], x[..., 1::2])."""
    # x: [T, H, D], cos/sin: [T, 1, D//2]
    xf = x.float()
    x0 = xf[..., 0::2]
    x1 = xf[..., 1::2]
    o0 = x0 * cos - x1 * sin
    o1 = x0 * sin + x1 * cos
    return torch.stack((o0, o1), dim=-1).flatten(-2)


class MuseGlimmerLayer(nn.Module):
    def __init__(self, il, tensors, n_head, n_head_kv, head_dim, rms_eps, is_swa, swa_window):
        super().__init__()
        self.il = il
        self.n_head = n_head
        self.n_head_kv = n_head_kv
        self.head_dim = head_dim
        self.rms_eps = rms_eps
        self.is_swa = is_swa
        self.swa_window = swa_window
        self.kq_scale = 1.0 / math.sqrt(float(head_dim))

        # Trainable F32 norms
        self.attn_norm = nn.Parameter(tensors["attn_norm"])
        self.post_attention_norm = nn.Parameter(tensors["post_attention_norm"])
        self.ffn_norm = nn.Parameter(tensors["ffn_norm"])
        self.post_ffw_norm = nn.Parameter(tensors["post_ffw_norm"])

        # Frozen QK norms (F32, tiny)
        self.register_buffer("attn_q_norm", tensors["attn_q_norm"])
        self.register_buffer("attn_k_norm", tensors["attn_k_norm"])

        # Frozen Q4_1 attention weights
        self.attn_q = tensors["attn_q"]
        self.attn_k = tensors["attn_k"]
        self.attn_v = tensors["attn_v"]
        self.attn_gate = tensors["attn_gate"]
        self.attn_output = tensors["attn_output"]

        # FFN weights (TQ1_58 trainable scale or Q4_1 frozen for Hybrid down_proj)
        self.ffn_gate = tensors["ffn_gate"]
        self.ffn_up = tensors["ffn_up"]
        self.ffn_down = tensors["ffn_down"]

    def forward(self, inpL, cos, sin, attn_mask):
        T, D = inpL.shape
        inpSA = inpL

        # Pre-attention norm
        cur = rms_norm(inpL, self.attn_norm, self.rms_eps)
        cur_bf16 = cur.to(torch.bfloat16)

        gate = self.attn_gate(cur_bf16).float()
        Q = self.attn_q(cur_bf16).float().view(T, self.n_head, self.head_dim)
        K = self.attn_k(cur_bf16).float().view(T, self.n_head_kv, self.head_dim)
        V = self.attn_v(cur_bf16).float().view(T, self.n_head_kv, self.head_dim)

        # QK-norm + Normal RoPE (Muse Glimmer uses NoPE on full-attention layers where is_swa=False!)
        Q = rms_norm(Q, self.attn_q_norm, self.rms_eps)
        K = rms_norm(K, self.attn_k_norm, self.rms_eps)
        if self.is_swa:
            Q = apply_normal_rope(Q, cos, sin)
            K = apply_normal_rope(K, cos, sin)

        # Explicit GQA SDPA via rocBLAS bmm (exact FP32 softmax, zero gfx1151 SDPA kernel issues)
        n_rep = self.n_head // self.n_head_kv
        q_t = Q.transpose(0, 1).contiguous().to(torch.bfloat16)  # [H, T, Dh]
        k_t = K.transpose(0, 1).repeat_interleave(n_rep, dim=0).contiguous().to(torch.bfloat16)
        v_t = V.transpose(0, 1).repeat_interleave(n_rep, dim=0).contiguous().to(torch.bfloat16)
        scores = torch.bmm(q_t, k_t.transpose(1, 2)).float() * self.kq_scale
        scores = scores + attn_mask
        probs = torch.softmax(scores, dim=-1).to(torch.bfloat16)
        attn_out = torch.bmm(probs, v_t).transpose(0, 1).contiguous().view(T, self.n_head * self.head_dim).float()

        # Attention output gate + O projection
        gated = (attn_out * torch.sigmoid(gate)).to(torch.bfloat16)
        cur = self.attn_output(gated).float()
        cur = rms_norm(cur, self.post_attention_norm, POST_NORM_EPS)

        ffn_inp = cur + inpSA

        # Pre-FFN norm + SwiGLU FFN
        cur = rms_norm(ffn_inp, self.ffn_norm, self.rms_eps).to(torch.bfloat16)
        g = self.ffn_gate(cur).float()
        u = self.ffn_up(cur).float()
        h = (F.silu(g) * u).to(torch.bfloat16)
        cur = self.ffn_down(h).float()

        # Post-FFN norm + residual
        cur = rms_norm(cur, self.post_ffw_norm, POST_NORM_EPS)
        return cur + ffn_inp


class MuseGlimmerE2E(nn.Module):
    def __init__(self, gguf_path, device):
        super().__init__()
        t0 = time.time()
        self.device = device
        self.kv = read_gguf_kv(gguf_path)
        self.n_layer = int(self.kv["muse-glimmer.block_count"])
        self.n_embd = int(self.kv["muse-glimmer.embedding_length"])
        self.n_ff = int(self.kv["muse-glimmer.feed_forward_length"])
        self.n_head = int(self.kv["muse-glimmer.attention.head_count"])
        self.n_head_kv = int(self.kv["muse-glimmer.attention.head_count_kv"])
        self.head_dim = int(self.kv["muse-glimmer.attention.key_length"])
        self.rms_eps = float(self.kv["muse-glimmer.attention.layer_norm_rms_epsilon"])
        self.rope_freq_base = float(self.kv["muse-glimmer.rope.freq_base"])
        self.rope_freq_base_swa = float(self.kv.get("muse-glimmer.rope.freq_base_swa", self.rope_freq_base))
        self.logit_scale = float(self.kv["muse-glimmer.logit_scale"])
        self.softcap = float(self.kv.get("muse-glimmer.final_logit_softcapping", 0.0))
        self.swa_window = int(self.kv.get("muse-glimmer.attention.sliding_window", 2048))
        swa_pat = self.kv.get("muse-glimmer.attention.sliding_window_pattern")
        if swa_pat is None:
            swa_pat = [(i % 4) != 3 for i in range(self.n_layer)]
        self.swa_pattern = [bool(x) for x in swa_pat]

        with open(gguf_path, "rb") as f:
            hdr = q.parse_gguf_header(f.read(16 * 1024 * 1024))
        self.hdr = hdr
        info_map = {inf["name"]: inf for inf in hdr["infos"]}
        self.info_map = info_map

        digit4_lut = build_digit4_pack2_lut(device)
        self.register_buffer("trit4_lut", build_trit4_bf16_lut(device))

        def read_raw(name):
            inf = info_map[name]
            t = inf["type"]
            dims = inf["dims"]
            if t == GGML_TYPE_F32:
                nbytes = int(np.prod(dims)) * 4
            elif t == GGML_TYPE_Q4_1:
                K, N = dims[0], dims[1]
                nbytes = N * (K // 32) * 20
            elif t == GGML_TYPE_TQ1_58:
                K, N = dims[0], dims[1]
                nbytes = N * (K // 256) * 53
            else:
                raise ValueError(f"Unsupported tensor {name} type={t}")
            with open(gguf_path, "rb") as f:
                f.seek(hdr["data_start"] + inf["offset"])
                return np.frombuffer(f.read(nbytes), dtype=np.uint8).copy(), inf

        def load_f32(name):
            raw, inf = read_raw(name)
            return torch.from_numpy(raw.view(np.float32).copy()).to(device)

        def load_linear(name):
            raw, inf = read_raw(name)
            K, N = inf["dims"][0], inf["dims"][1]
            if inf["type"] == GGML_TYPE_Q4_1:
                return FrozenQ4_1Weight(raw, N, K, device)
            if inf["type"] == GGML_TYPE_TQ1_58:
                G = K // 256
                t_packed, alpha = decode_tq1_58_raw_gpu(raw, N, G, digit4_lut, device)
                return TrainableTQ1_58Weight(t_packed, alpha, self.trit4_lut)
            raise ValueError(f"Unsupported linear type {inf['type']} for {name}")

        self.tok_embd = load_linear("token_embd.weight")
        self.lm_head = load_linear("output.weight")
        self.output_norm = nn.Parameter(load_f32("output_norm.weight"))

        layers = []
        n_tq = 0
        for il in range(self.n_layer):
            pfx = f"blk.{il}."
            tdict = {
                "attn_norm": load_f32(pfx + "attn_norm.weight"),
                "post_attention_norm": load_f32(pfx + "post_attention_norm.weight"),
                "ffn_norm": load_f32(pfx + "ffn_norm.weight"),
                "post_ffw_norm": load_f32(pfx + "post_ffw_norm.weight"),
                "attn_q_norm": load_f32(pfx + "attn_q_norm.weight"),
                "attn_k_norm": load_f32(pfx + "attn_k_norm.weight"),
                "attn_q": load_linear(pfx + "attn_q.weight"),
                "attn_k": load_linear(pfx + "attn_k.weight"),
                "attn_v": load_linear(pfx + "attn_v.weight"),
                "attn_gate": load_linear(pfx + "attn_gate.weight"),
                "attn_output": load_linear(pfx + "attn_output.weight"),
                "ffn_gate": load_linear(pfx + "ffn_gate.weight"),
                "ffn_up": load_linear(pfx + "ffn_up.weight"),
                "ffn_down": load_linear(pfx + "ffn_down.weight"),
            }
            for k_fn in ("ffn_gate", "ffn_up", "ffn_down"):
                if isinstance(tdict[k_fn], TrainableTQ1_58Weight):
                    n_tq += 1
            layers.append(
                MuseGlimmerLayer(
                    il, tdict, self.n_head, self.n_head_kv, self.head_dim,
                    self.rms_eps, self.swa_pattern[il], self.swa_window,
                )
            )
        self.layers = nn.ModuleList(layers)
        del digit4_lut
        torch.cuda.empty_cache()

        vram_gb = torch.cuda.memory_allocated(device) / (1024 ** 3)
        mode_str = "Pure" if n_tq == 3 * self.n_layer else f"Hybrid ({n_tq} TQ1_58 projs)"
        print(f"Loaded {mode_str} model ({self.n_layer} layers) in {time.time()-t0:.1f}s | GPU mem = {vram_gb:.2f} GiB", flush=True)

    def _rope_tables(self, T):
        pos = torch.arange(T, device=self.device, dtype=torch.float32)
        half = self.head_dim // 2
        idx = torch.arange(half, device=self.device, dtype=torch.float32)
        inv_full = 1.0 / (self.rope_freq_base ** (2.0 * idx / float(self.head_dim)))
        ang_full = pos[:, None] * inv_full[None, :]
        cos_full = torch.cos(ang_full).unsqueeze(1)
        sin_full = torch.sin(ang_full).unsqueeze(1)
        if self.rope_freq_base_swa == self.rope_freq_base:
            return cos_full, sin_full, cos_full, sin_full
        inv_swa = 1.0 / (self.rope_freq_base_swa ** (2.0 * idx / float(self.head_dim)))
        ang_swa = pos[:, None] * inv_swa[None, :]
        return cos_full, sin_full, torch.cos(ang_swa).unsqueeze(1), torch.sin(ang_swa).unsqueeze(1)

    def forward_hidden(self, token_ids, use_checkpoint=True):
        T = token_ids.shape[0]
        cos_full, sin_full, cos_swa, sin_swa = self._rope_tables(T)
        q_pos = torch.arange(T, device=self.device)[:, None]
        k_pos = torch.arange(T, device=self.device)[None, :]
        causal_allowed = k_pos <= q_pos
        full_mask = torch.zeros((1, T, T), device=self.device, dtype=torch.float32)
        full_mask.masked_fill_(~causal_allowed.unsqueeze(0), float("-inf"))
        if T > self.swa_window:
            swa_allowed = causal_allowed & ((q_pos - k_pos) < self.swa_window)
            swa_mask = torch.zeros((1, T, T), device=self.device, dtype=torch.float32)
            swa_mask.masked_fill_(~swa_allowed.unsqueeze(0), float("-inf"))
        else:
            swa_mask = full_mask

        with torch.no_grad():
            x = self.tok_embd.embed_rows_f32(token_ids)
            x = rms_norm(x, None, self.rms_eps)
        if use_checkpoint:
            # Make input require grad so checkpointing preserves backward through layer 0
            x = x.detach().requires_grad_(True)

        for layer in self.layers:
            c = cos_swa if layer.is_swa else cos_full
            s = sin_swa if layer.is_swa else sin_full
            m = swa_mask if layer.is_swa else full_mask
            if use_checkpoint:
                x = checkpoint(layer, x, c, s, m, use_reentrant=False)
            else:
                x = layer(x, c, s, m)

        return rms_norm(x, self.output_norm, self.rms_eps)

    def compute_chunked_kld(self, hidden, top_ids, top_probs, tail_probs, backward_scale=None, sub_tokens=128):
        """Compute exact (K+1)-bin KL(P_teacher || Q_student) and optionally backprop into hidden."""
        T = hidden.shape[0]
        W_out_bf16 = self.lm_head.dequant_bf16()
        grad_hidden = torch.zeros_like(hidden) if backward_scale is not None else None
        total_kld = 0.0
        total_top1_acc = 0.0

        for s0 in range(0, T, sub_tokens):
            s1 = min(T, s0 + sub_tokens)
            h_sub = hidden[s0:s1].detach().requires_grad_(backward_scale is not None)
            logits = F.linear(h_sub.to(torch.bfloat16), W_out_bf16).float()
            if self.softcap > 0.0:
                logits = self.softcap * torch.tanh(logits * (self.logit_scale / self.softcap))
            else:
                logits = logits * self.logit_scale

            ids_sub = top_ids[s0:s1].long()
            p_sub = top_probs[s0:s1]
            ptail_sub = tail_probs[s0:s1]

            lse = torch.logsumexp(logits, dim=-1, keepdim=True)
            top_z = torch.gather(logits, -1, ids_sub)
            log_q_top = top_z - lse
            q_top_sum = torch.exp(log_q_top).sum(dim=-1).clamp(max=1.0 - 1e-5)
            log_q_tail = torch.log1p(-q_top_sum)

            ce = -(p_sub * log_q_top).sum(dim=-1) - ptail_sub * log_q_tail
            ent = -(p_sub * torch.log(p_sub.clamp_min(1e-12))).sum(dim=-1) - ptail_sub * torch.log(ptail_sub.clamp_min(1e-12))
            kld_sub = (ce - ent).mean() * ((s1 - s0) / float(T))
            total_kld += float(kld_sub.item())

            with torch.no_grad():
                pred_top1 = logits.argmax(dim=-1)
                total_top1_acc += float((pred_top1 == ids_sub[:, 0]).float().sum().item())

            if backward_scale is not None:
                (kld_sub * backward_scale).backward()
                grad_hidden[s0:s1] = h_sub.grad

            del logits, lse, top_z, log_q_top, q_top_sum, log_q_tail, ce, ent, kld_sub, h_sub

        del W_out_bf16
        if backward_scale is not None:
            hidden.backward(grad_hidden)
        return total_kld, total_top1_acc / float(T)

    def get_param_groups(self, lr_alpha, lr_norm, train_attn_norms=True):
        alpha_params = []
        norm_params = [self.output_norm]
        for layer in self.layers:
            for mod_name in ("ffn_gate", "ffn_up", "ffn_down"):
                m = getattr(layer, mod_name)
                if isinstance(m, TrainableTQ1_58Weight):
                    alpha_params.append(m.log_alpha)
            norm_params.append(layer.ffn_norm)
            norm_params.append(layer.post_ffw_norm)
            if train_attn_norms:
                norm_params.append(layer.attn_norm)
                norm_params.append(layer.post_attention_norm)
            else:
                layer.attn_norm.requires_grad_(False)
                layer.post_attention_norm.requires_grad_(False)
        groups = []
        if lr_alpha > 0 and alpha_params:
            groups.append({"params": alpha_params, "lr": lr_alpha, "name": "alpha"})
        else:
            for p in alpha_params:
                p.requires_grad_(False)
        if lr_norm > 0 and norm_params:
            groups.append({"params": norm_params, "lr": lr_norm, "name": "norm"})
        else:
            for p in norm_params:
                p.requires_grad_(False)
        return groups, alpha_params, norm_params

    @torch.no_grad()
    def snapshot_state_cpu(self, alpha_params, norm_params):
        return (
            [p.detach().half().cpu().clone() for p in alpha_params],
            [p.detach().float().cpu().clone() for p in norm_params],
        )

    @torch.no_grad()
    def restore_state_cpu(self, snap, alpha_params, norm_params):
        a_snap, n_snap = snap
        for p, s in zip(alpha_params, a_snap):
            p.copy_(s.to(device=p.device, dtype=p.dtype))
        for p, s in zip(norm_params, n_snap):
            p.copy_(s.to(device=p.device, dtype=p.dtype))

    @torch.no_grad()
    def save_to_gguf(self, src_path, dst_path):
        t0 = time.time()
        os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
        if os.path.abspath(src_path) != os.path.abspath(dst_path):
            if os.path.exists(dst_path):
                os.remove(dst_path)
            shutil.copyfile(src_path, dst_path)
            print(f"Copied {src_path} -> {dst_path} in {time.time()-t0:.1f}s", flush=True)

        t1 = time.time()
        with open(dst_path, "r+b") as f:
            def write_f32(name, param):
                inf = self.info_map[name]
                assert inf["type"] == GGML_TYPE_F32
                raw = param.detach().float().cpu().numpy().astype(np.float32).tobytes()
                f.seek(self.hdr["data_start"] + inf["offset"])
                f.write(raw)

            def write_tq1_58_scales(name, mod):
                inf = self.info_map[name]
                assert inf["type"] == GGML_TYPE_TQ1_58
                K, N = inf["dims"][0], inf["dims"][1]
                G = K // 256
                nbytes = N * G * 53
                off = self.hdr["data_start"] + inf["offset"]
                f.seek(off)
                buf = bytearray(f.read(nbytes))
                arr = np.frombuffer(buf, dtype=np.uint8).reshape(N, G, 53)
                a16_u8 = mod.get_alpha_fp16_np().view(np.uint8).reshape(N, G, 2)
                arr[:, :, 51:53] = a16_u8
                f.seek(off)
                f.write(buf)

            write_f32("output_norm.weight", self.output_norm)
            n_scales_written = 0
            for il, layer in enumerate(self.layers):
                pfx = f"blk.{il}."
                write_f32(pfx + "attn_norm.weight", layer.attn_norm)
                write_f32(pfx + "post_attention_norm.weight", layer.post_attention_norm)
                write_f32(pfx + "ffn_norm.weight", layer.ffn_norm)
                write_f32(pfx + "post_ffw_norm.weight", layer.post_ffw_norm)
                for mname in ("ffn_gate", "ffn_up", "ffn_down"):
                    mod = getattr(layer, mname)
                    if isinstance(mod, TrainableTQ1_58Weight):
                        write_tq1_58_scales(pfx + mname + ".weight", mod)
                        n_scales_written += 1

        print(f"Wrote updated norms + {n_scales_written} TQ1_58 scale tensors to {dst_path} in {time.time()-t1:.1f}s", flush=True)


def load_logits_dataset(dir_path):
    meta = {}
    with open(os.path.join(dir_path, "meta.txt"), "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if "=" in line:
                k, v = line.split("=", 1)
                meta[k.strip()] = int(v.strip())
    n_chunks = meta["n_chunks"]
    n_ctx = meta["n_ctx"]
    K = meta["topk"]
    tokens = np.fromfile(os.path.join(dir_path, "tokens.bin"), dtype=np.int32).reshape(n_chunks, n_ctx)
    top_ids = np.fromfile(os.path.join(dir_path, "topk_ids.bin"), dtype=np.int32).reshape(n_chunks, n_ctx, K)
    top_probs = np.fromfile(os.path.join(dir_path, "topk_probs.bin"), dtype=np.float32).reshape(n_chunks, n_ctx, K)
    tail_probs = np.fromfile(os.path.join(dir_path, "tail_probs.bin"), dtype=np.float32).reshape(n_chunks, n_ctx)
    lse = np.fromfile(os.path.join(dir_path, "lse.bin"), dtype=np.float32).reshape(n_chunks, n_ctx)
    return {
        "n_chunks": n_chunks,
        "n_ctx": n_ctx,
        "topk": K,
        "tokens": tokens,
        "top_ids": top_ids,
        "top_probs": top_probs,
        "tail_probs": tail_probs,
        "lse": lse,
    }


@torch.no_grad()
def run_parity_check(model, parity_dir):
    ds = load_logits_dataset(parity_dir)
    dev = model.device
    toks = torch.from_numpy(ds["tokens"][0]).to(dev, dtype=torch.long)
    top_ids = torch.from_numpy(ds["top_ids"][0]).to(dev)
    top_probs = torch.from_numpy(ds["top_probs"][0]).to(dev)
    tail_probs = torch.from_numpy(ds["tail_probs"][0]).to(dev)
    ref_lse = torch.from_numpy(ds["lse"][0]).to(dev)

    hidden = model.forward_hidden(toks, use_checkpoint=False)
    W_out_bf16 = model.lm_head.dequant_bf16()
    T = toks.shape[0]
    lse_list = []
    top1_hits = 0
    kld_sum = 0.0
    for s0 in range(0, T, 128):
        s1 = min(T, s0 + 128)
        logits = F.linear(hidden[s0:s1].to(torch.bfloat16), W_out_bf16).float()
        if model.softcap > 0.0:
            logits = model.softcap * torch.tanh(logits * (model.logit_scale / model.softcap))
        else:
            logits = logits * model.logit_scale
        lse = torch.logsumexp(logits, dim=-1)
        lse_list.append(lse)
        ids_sub = top_ids[s0:s1].long()
        p_sub = top_probs[s0:s1]
        pt_sub = tail_probs[s0:s1]
        log_q_top = torch.gather(logits, -1, ids_sub) - lse.unsqueeze(-1)
        q_top_sum = torch.exp(log_q_top).sum(dim=-1).clamp(max=1.0 - 1e-5)
        log_q_tail = torch.log1p(-q_top_sum)
        ce = -(p_sub * log_q_top).sum(dim=-1) - pt_sub * log_q_tail
        ent = -(p_sub * torch.log(p_sub.clamp_min(1e-12))).sum(dim=-1) - pt_sub * torch.log(pt_sub.clamp_min(1e-12))
        kld_sum += float((ce - ent).sum().item())
        top1_hits += int((logits.argmax(dim=-1) == ids_sub[:, 0]).sum().item())
    del W_out_bf16
    got_lse = torch.cat(lse_list, dim=0)
    lse_mae = float((got_lse - ref_lse).abs().mean().item())
    top1_rate = top1_hits / float(T)
    self_kld = kld_sum / float(T)
    print(f"[PARITY GATE] top1_match={top1_rate*100:.2f}% ({top1_hits}/{T}) | self_KLD(llama||pt)={self_kld:.6f} | lse_MAE={lse_mae:.5f}", flush=True)
    if top1_rate < 0.90 or self_kld > 0.05:
        raise RuntimeError(f"PARITY GATE FAILED: top1={top1_rate:.4f}, self_KLD={self_kld:.6f}")


@torch.no_grad()
def evaluate_dataset(model, ds, max_chunks=0):
    dev = model.device
    n = ds["n_chunks"] if max_chunks <= 0 else min(max_chunks, ds["n_chunks"])
    kld_sum = 0.0
    top1_sum = 0.0
    for c in range(n):
        toks = torch.from_numpy(ds["tokens"][c]).to(dev, dtype=torch.long)
        ids = torch.from_numpy(ds["top_ids"][c]).to(dev)
        probs = torch.from_numpy(ds["top_probs"][c]).to(dev)
        tail = torch.from_numpy(ds["tail_probs"][c]).to(dev)
        hidden = model.forward_hidden(toks, use_checkpoint=False)
        kld, top1 = model.compute_chunked_kld(hidden, ids, probs, tail, backward_scale=None)
        kld_sum += kld
        top1_sum += top1
    return kld_sum / float(n), top1_sum / float(n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="source GGUF (Pure or Hybrid v4)")
    ap.add_argument("--out", required=True, help="output distilled GGUF (v5)")
    ap.add_argument("--train-dir", required=True, help="calib-dump --logits-topk directory for training")
    ap.add_argument("--valid-dir", required=True, help="calib-dump --logits-topk directory for validation")
    ap.add_argument("--parity-dir", default=None, help="optional calib-dump --logits-topk directory of --src for pre-training parity gate")
    ap.add_argument("--parity-only", action="store_true", help="only run parity gate and initial validation then exit")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-train-chunks", type=int, default=0, help="limit train chunks per epoch (0 = all)")
    ap.add_argument("--grad-accum", type=int, default=4, help="chunks accumulated per optimizer step")
    ap.add_argument("--lr-alpha", type=float, default=2e-3, help="learning rate for TQ1_58 log_alpha")
    ap.add_argument("--lr-norm", type=float, default=5e-4, help="learning rate for F32 norms")
    ap.add_argument("--no-attn-norms", action="store_true", help="freeze attn_norm and post_attention_norm (train only FFN+output norms)")
    ap.add_argument("--anchor-wd", type=float, default=0.5, help="decoupled AdamW-style trust-region pull toward initial v4 params")
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=8, help="evaluate validation every N optimizer steps")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    model = MuseGlimmerE2E(args.src, device)

    if args.parity_dir:
        run_parity_check(model, args.parity_dir)

    valid_ds = load_logits_dataset(args.valid_dir)
    t_ev = time.time()
    init_val_kld, init_val_top1 = evaluate_dataset(model, valid_ds)
    print(f"[INIT VALID] KLD={init_val_kld:.5f} | top1_vs_teacher={init_val_top1*100:.2f}% ({valid_ds['n_chunks']} chunks in {time.time()-t_ev:.1f}s)", flush=True)
    if args.parity_only:
        return

    train_ds = load_logits_dataset(args.train_dir)
    n_train = train_ds["n_chunks"] if args.max_train_chunks <= 0 else min(args.max_train_chunks, train_ds["n_chunks"])
    groups, alpha_params, norm_params = model.get_param_groups(
        args.lr_alpha, args.lr_norm, train_attn_norms=not args.no_attn_norms
    )
    n_alpha_el = sum(p.numel() for p in alpha_params)
    n_norm_el = sum(p.numel() for p in norm_params)
    print(f"Trainable: alpha={n_alpha_el:,} (lr={args.lr_alpha}) | norms={n_norm_el:,} (lr={args.lr_norm}) | chunks={n_train} x {args.epochs} ep | accum={args.grad_accum}", flush=True)

    # Save anchor copies (fp16 for alpha -> ~160 MB, fp32 for norms -> ~5 MB) for L2 trust region
    alpha_anchor = [p.detach().half().clone() for p in alpha_params] if args.anchor_wd > 0 else None
    norm_anchor = [p.detach().float().clone() for p in norm_params] if args.anchor_wd > 0 else None

    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    total_steps = max(1, (n_train * args.epochs + args.grad_accum - 1) // args.grad_accum)
    warmup_steps = min(4, max(1, total_steps // 10))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_val_kld = init_val_kld
    best_val_top1 = init_val_top1
    best_snap = model.snapshot_state_cpu(alpha_params, norm_params)

    rng = np.random.default_rng(args.seed)
    opt_step = 0
    t_start = time.time()

    for ep in range(args.epochs):
        order = rng.permutation(n_train)
        opt.zero_grad(set_to_none=True)
        acc_kld = 0.0
        acc_top1 = 0.0
        acc_cnt = 0
        t_step = time.time()

        for idx_i, c in enumerate(order):
            toks = torch.from_numpy(train_ds["tokens"][c]).to(device, dtype=torch.long)
            ids = torch.from_numpy(train_ds["top_ids"][c]).to(device)
            probs = torch.from_numpy(train_ds["top_probs"][c]).to(device)
            tail = torch.from_numpy(train_ds["tail_probs"][c]).to(device)

            remaining = n_train - (idx_i - acc_cnt)
            denom = min(args.grad_accum, remaining)
            hidden = model.forward_hidden(toks, use_checkpoint=True)
            kld_c, top1_c = model.compute_chunked_kld(
                hidden, ids, probs, tail, backward_scale=1.0 / float(denom)
            )
            acc_kld += kld_c
            acc_top1 += top1_c
            acc_cnt += 1
            del hidden, toks, ids, probs, tail

            if acc_cnt >= denom:
                grad_norm = 0.0
                if args.grad_clip > 0.0:
                    all_p = [p for g in groups for p in g["params"] if p.grad is not None]
                    grad_norm = float(torch.nn.utils.clip_grad_norm_(all_p, args.grad_clip).item())

                opt.step()
                # Decoupled trust-region anchor pull toward initial v4 params (scale-invariant across 81M alpha vs 1.4M norms)
                if args.anchor_wd > 0.0:
                    with torch.no_grad():
                        for g in opt.param_groups:
                            decay = g["lr"] * args.anchor_wd
                            if g.get("name") == "alpha" and alpha_anchor is not None:
                                for p, a0 in zip(alpha_params, alpha_anchor):
                                    p.add_(a0.float() - p, alpha=decay)
                            elif g.get("name") == "norm" and norm_anchor is not None:
                                for p, n0 in zip(norm_params, norm_anchor):
                                    p.add_(n0 - p, alpha=decay)

                sched.step()
                opt.zero_grad(set_to_none=True)
                opt_step += 1

                lr_now = opt.param_groups[0]["lr"]
                dt = time.time() - t_step
                print(
                    f"ep={ep+1}/{args.epochs} step={opt_step:3d}/{total_steps} "
                    f"train_KLD={acc_kld/acc_cnt:.5f} top1={acc_top1/acc_cnt*100:.2f}% "
                    f"gnorm={grad_norm:.3f} lr={lr_now:.2e} ({dt:.1f}s)",
                    flush=True,
                )
                acc_kld = 0.0
                acc_top1 = 0.0
                acc_cnt = 0
                t_step = time.time()

                if (args.eval_every > 0 and opt_step % args.eval_every == 0) or opt_step == total_steps:
                    t_ev = time.time()
                    val_kld, val_top1 = evaluate_dataset(model, valid_ds)
                    improved = val_kld < best_val_kld
                    if improved:
                        best_val_kld = val_kld
                        best_val_top1 = val_top1
                        best_snap = model.snapshot_state_cpu(alpha_params, norm_params)
                    mark = " *BEST*" if improved else ""
                    print(
                        f"  [VALID step={opt_step}] KLD={val_kld:.5f} (init={init_val_kld:.5f}, best={best_val_kld:.5f}) "
                        f"| top1={val_top1*100:.2f}% ({time.time()-t_ev:.1f}s){mark}",
                        flush=True,
                    )

    print(
        f"Training finished in {time.time()-t_start:.1f}s | Valid KLD: {init_val_kld:.5f} -> {best_val_kld:.5f} "
        f"(delta={best_val_kld - init_val_kld:+.5f}) | top1: {init_val_top1*100:.2f}% -> {best_val_top1*100:.2f}%",
        flush=True,
    )
    model.restore_state_cpu(best_snap, alpha_params, norm_params)
    model.save_to_gguf(args.src, args.out)


if __name__ == "__main__":
    main()
