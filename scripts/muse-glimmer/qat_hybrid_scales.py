#!/usr/bin/env python3
"""Layer-wise QAT of gate/up ternary scales with down_proj fixed to exact Q4_1."""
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

from qat_ffn_scales import _TernaryScaleBF16STE, load_imatrix, load_proj_gpu, write_projection


class HybridFFN(torch.nn.Module):
    def __init__(self, gate, up, fixed_down, gate_trits=None, up_trits=None, trit_ste=False, trit_freeze_zeros=False):
        super().__init__()
        self.trit_ste = trit_ste
        self.trit_freeze_zeros = trit_freeze_zeros
        t_gate = (gate[0] if gate_trits is None else gate_trits).round().to(torch.int8).contiguous()
        t_up = (up[0] if up_trits is None else up_trits).round().to(torch.int8).contiguous()
        self.register_buffer("T_gate", t_gate)
        self.register_buffer("T_up", t_up)
        self.log_gate = torch.nn.Parameter(torch.log(gate[1].clamp_min(1e-8)).contiguous())
        self.log_up = torch.nn.Parameter(torch.log(up[1].clamp_min(1e-8)).contiguous())
        self.trit_float = torch.nn.ParameterDict()
        self.trit_mask = {}
        if trit_ste:
            for mod, data, t_init in (("gate_proj", gate, self.T_gate), ("up_proj", up, self.T_up)):
                a = data[1].clamp_min(1e-8)
                w = data[2]
                latent = (w / a[..., None]).clamp(-3.0, 3.0)
                mask = (t_init != 0) if trit_freeze_zeros else None
                if mask is not None:
                    latent = torch.where(mask, latent, torch.zeros_like(latent))
                self.trit_float[mod] = torch.nn.Parameter(latent.clone())
                self.trit_mask[mod] = mask
        self.fixed_down = fixed_down
        self.register_buffer("fixed_down_bf16", fixed_down.to(torch.bfloat16).contiguous())

    def weights_bf16(self, mod):
        if mod == "down_proj":
            return self.fixed_down_bf16
        loga = self.log_gate if mod == "gate_proj" else self.log_up
        if self.trit_ste:
            return _TernaryScaleBF16STE.apply(self.trit_float[mod], loga, self.trit_mask[mod])
        T = self.T_gate if mod == "gate_proj" else self.T_up
        return _TernaryScaleBF16STE.apply(T, loga, None)

    def forward(self, x):
        x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
        g = F.linear(x_bf16, self.weights_bf16("gate_proj"))
        u = F.linear(x_bf16, self.weights_bf16("up_proj"))
        h = F.silu(g.float()) * u.float()
        return F.linear(h.to(torch.bfloat16), self.fixed_down_bf16).float()


def eval_rel(net, x, y):
    with torch.no_grad():
        pred = net(x)
        return float(((pred - y) ** 2).sum().item() / (y ** 2).sum().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-text", required=True, help="hybrid text GGUF (down_proj already Q4_1)")
    ap.add_argument("--src-vl", default=None, help="optional hybrid VL GGUF (omit for text-only output)")
    ap.add_argument("--out-text", required=True)
    ap.add_argument("--out-vl", default=None, help="optional hybrid VL GGUF output (required if --src-vl is set)")
    ap.add_argument("--imatrix", required=True)
    ap.add_argument("--calib-dir", default=os.path.join(WORK_DIR, "calib_official"))
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    ap.add_argument("--grad-clip", type=float, default=0.0)
    ap.add_argument("--train-tokens", type=int, default=1536)
    ap.add_argument("--layers", default="0-51")
    ap.add_argument("--auto-recompute-trits", action="store_true",
                    help="recompute gate/up trits after training and keep them only if validation MSE improves")
    ap.add_argument("--trit-ste", action="store_true",
                    help="also update continuous latent ternary gate/up weights with straight-through Adam")
    ap.add_argument("--trit-lr", type=float, default=5e-3,
                    help="learning rate for --trit-ste latent weight updates")
    ap.add_argument("--trit-freeze-zeros", action="store_true",
                    help="with --trit-ste, keep originally zero trits fixed")
    ap.add_argument("--skip-copy", action="store_true")
    args = ap.parse_args()
    if bool(args.src_vl) != bool(args.out_vl) and not (args.skip_copy and args.out_vl):
        ap.error("--src-vl and --out-vl must be specified together (unless --skip-copy with --out-vl)")

    l0, l1 = [int(x) for x in args.layers.split("-")]
    torch.cuda.set_device(0)
    imatrix = load_imatrix(args.imatrix)
    out_paths = [args.out_text] + ([args.out_vl] if args.out_vl else [])
    copy_pairs = [(args.src_text, args.out_text)] + ([(args.src_vl, args.out_vl)] if args.src_vl and args.out_vl else [])
    t0 = time.time()
    if not args.skip_copy:
        for src, dst in copy_pairs:
            os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
            if os.path.exists(dst):
                os.remove(dst)
            shutil.copyfile(src, dst)
        print(f"copied hybrid GGUF(s) in {time.time()-t0:.1f}s", flush=True)

    files = {}
    for path in out_paths:
        with open(path, "rb") as f:
            hdr = q.parse_gguf_header(f.read(16 * 1024 * 1024))
        for inf in hdr["infos"]:
            if inf["name"].startswith("blk.") and (".ffn_gate.weight" in inf["name"] or ".ffn_up.weight" in inf["name"]):
                files.setdefault(inf["name"], []).append((path, hdr["data_start"] + inf["offset"]))

    shards = q.Shards()
    init_vas, final_vas = [], []
    total_flips, total_trits = 0, 0
    for layer in range(l0, l1 + 1):
        tl = time.time()
        gate = load_proj_gpu(shards, layer, "gate_proj", imatrix[f"blk.{layer}.ffn_gate.weight"])
        up = load_proj_gpu(shards, layer, "up_proj", imatrix[f"blk.{layer}.ffn_up.weight"])
        down = load_proj_gpu(shards, layer, "down_proj", None)
        hidden_size = gate[0].shape[1] * 256
        out_size = down[2].shape[0]
        fixed_down = down[2].reshape(out_size, -1).contiguous()
        x_all = np.fromfile(os.path.join(args.calib_dir, f"ffn_norm-{layer}.bin"), dtype=np.float32).reshape(-1, hidden_size)
        y_all = np.fromfile(os.path.join(args.calib_dir, f"ffn_out-{layer}.bin"), dtype=np.float32).reshape(-1, out_size)
        ntr = args.train_tokens
        if ntr <= 0 or ntr >= len(x_all):
            raise ValueError(f"train-tokens ({ntr}) must be in (0, {len(x_all)})")
        x_tr = torch.from_numpy(x_all[:ntr].copy()).cuda().to(torch.bfloat16)
        y_tr = torch.from_numpy(y_all[:ntr].copy()).cuda()
        x_va = torch.from_numpy(x_all[ntr:].copy()).cuda().to(torch.bfloat16)
        y_va = torch.from_numpy(y_all[ntr:].copy()).cuda()
        net = HybridFFN(gate, up, fixed_down, trit_ste=args.trit_ste, trit_freeze_zeros=args.trit_freeze_zeros).cuda()
        init_va = eval_rel(net, x_va, y_va)
        param_groups = [{"params": [net.log_gate, net.log_up], "lr": args.lr}]
        all_params = [net.log_gate, net.log_up]
        if args.trit_ste:
            trit_params = list(net.trit_float.parameters())
            param_groups.append({"params": trit_params, "lr": args.trit_lr})
            all_params.extend(trit_params)
        opt = torch.optim.Adam(param_groups)
        scheduler = None
        if args.lr_schedule == "cosine":
            eta_min = min(args.lr, args.trit_lr) * 0.05 if args.trit_ste else args.lr * 0.05
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.steps), eta_min=eta_min)
        for _ in range(args.steps):
            opt.zero_grad(set_to_none=True)
            pred = net(x_tr)
            loss = ((pred - y_tr) ** 2).mean()
            loss.backward()
            if args.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(all_params, args.grad_clip)
            opt.step()
            if args.trit_ste:
                with torch.no_grad():
                    for mod in ("gate_proj", "up_proj"):
                        net.trit_float[mod].clamp_(-3.0, 3.0)
                        if args.trit_freeze_zeros and net.trit_mask[mod] is not None:
                            net.trit_float[mod].mul_(net.trit_mask[mod])
            if scheduler is not None:
                scheduler.step()
        final_va = eval_rel(net, x_va, y_va)
        layer_flips = 0
        layer_trits = 0
        if args.trit_ste:
            out_gate = torch.clamp(torch.round(net.trit_float["gate_proj"].detach()), -1.0, 1.0)
            out_up = torch.clamp(torch.round(net.trit_float["up_proj"].detach()), -1.0, 1.0)
            if args.trit_freeze_zeros:
                if net.trit_mask["gate_proj"] is not None:
                    out_gate.mul_(net.trit_mask["gate_proj"])
                if net.trit_mask["up_proj"] is not None:
                    out_up.mul_(net.trit_mask["up_proj"])
            layer_flips += int((out_gate.to(torch.int8) != net.T_gate).sum().item())
            layer_flips += int((out_up.to(torch.int8) != net.T_up).sum().item())
            layer_trits += out_gate.numel() + out_up.numel()
        else:
            out_gate = gate[0]
            out_up = up[0]
        out_va = final_va
        use_recomputed = False
        if args.auto_recompute_trits:
            a_gate = torch.exp(net.log_gate).detach().half().float()
            a_up = torch.exp(net.log_up).detach().half().float()
            T_gate_new = torch.clamp(torch.round(gate[2] * torch.where(a_gate > 0, 1.0 / a_gate, torch.zeros_like(a_gate))[..., None]), -1.0, 1.0)
            T_up_new = torch.clamp(torch.round(up[2] * torch.where(a_up > 0, 1.0 / a_up, torch.zeros_like(a_up))[..., None]), -1.0, 1.0)
            net_re = HybridFFN(gate, up, fixed_down, gate_trits=T_gate_new, up_trits=T_up_new).cuda()
            net_re.log_gate.data.copy_(net.log_gate.data)
            net_re.log_up.data.copy_(net.log_up.data)
            out_va = eval_rel(net_re, x_va, y_va)
            if out_va < final_va:
                out_gate = T_gate_new
                out_up = T_up_new
                use_recomputed = True
            else:
                out_va = final_va
            del net_re, T_gate_new, T_up_new, a_gate, a_up
        for mod, T, loga in (("gate_proj", out_gate, net.log_gate), ("up_proj", out_up, net.log_up)):
            key = f"blk.{layer}.ffn_{'gate' if mod == 'gate_proj' else 'up'}.weight"
            a16 = torch.exp(loga).detach().half().float()
            write_projection(files, key, T, a16)
        init_vas.append(init_va)
        final_vas.append(out_va)
        total_flips += layer_flips
        total_trits += layer_trits
        flip_msg = f" flips={100.0 * layer_flips / layer_trits:.2f}%" if args.trit_ste and layer_trits else ""
        print(
            f"layer {layer:2d}: val rel {init_va:.4f} -> {final_va:.4f}"
            + (f" (recomputed {out_va:.4f}, used={use_recomputed})" if args.auto_recompute_trits else "")
            + flip_msg
            + f"  {time.time()-tl:.1f}s",
            flush=True,
        )
        del gate, up, down, fixed_down, net, x_tr, y_tr, x_va, y_va, x_all, y_all
        torch.cuda.empty_cache()
    shards.close()
    flip_sum = f", total_flips={100.0 * total_flips / total_trits:.2f}%" if args.trit_ste and total_trits else ""
    print(f"all done in {time.time()-t0:.1f}s (mean val rel {np.mean(init_vas):.4f} -> {np.mean(final_vas):.4f}{flip_sum})", flush=True)


if __name__ == "__main__":
    main()
