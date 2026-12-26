#!/usr/bin/env python3
"""Layer-wise QAT of gate/up ternary weights, scales, and norms with down_proj fixed to exact Q4_1."""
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

from qat_ffn_scales import (
    _TernaryScaleBF16STE,
    apply_post_norm,
    load_imatrix,
    load_raw_proj_gpu,
    make_minibatch_indices,
    parse_layers,
    quantize_ternary_gptq_gpu,
    quantize_ternary_gpu,
    read_f32_tensor,
    select_auto_smooth_in,
    write_f32_tensor,
    write_projection,
)


class HybridFFN(torch.nn.Module):
    def __init__(
        self,
        gate,
        up,
        fixed_down,
        gate_trits=None,
        up_trits=None,
        trit_ste=False,
        trit_freeze_zeros=False,
        inv_s_init=None,
        post_w_init=None,
        train_in_norm=False,
        train_post_norm=False,
    ):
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
        self.inv_s = None
        if inv_s_init is not None:
            self.inv_s = torch.nn.Parameter(inv_s_init.float().clone().contiguous(), requires_grad=train_in_norm)
        self.post_w = None
        if post_w_init is not None:
            self.post_w = torch.nn.Parameter(post_w_init.float().clone().contiguous(), requires_grad=train_post_norm)

    def weights_bf16(self, mod, frozen_trits=None):
        if mod == "down_proj":
            return self.fixed_down_bf16
        loga = self.log_gate if mod == "gate_proj" else self.log_up
        if frozen_trits is not None:
            return _TernaryScaleBF16STE.apply(frozen_trits[mod], loga, None)
        if self.trit_ste:
            return _TernaryScaleBF16STE.apply(self.trit_float[mod], loga, self.trit_mask[mod])
        T = self.T_gate if mod == "gate_proj" else self.T_up
        return _TernaryScaleBF16STE.apply(T, loga, None)

    def forward(self, x, frozen_trits=None):
        if self.inv_s is not None:
            x_bf16 = (x.float() * self.inv_s[None, :]).to(torch.bfloat16)
        else:
            x_bf16 = x if x.dtype == torch.bfloat16 else x.to(torch.bfloat16)
        g = F.linear(x_bf16, self.weights_bf16("gate_proj", frozen_trits))
        u = F.linear(x_bf16, self.weights_bf16("up_proj", frozen_trits))
        h = F.silu(g.float()) * u.float()
        return F.linear(h.to(torch.bfloat16), self.fixed_down_bf16).float()


def eval_rel(net, x, y, y_pn=None, frozen_trits=None):
    with torch.no_grad():
        pred = net(x, frozen_trits=frozen_trits)
        raw_rel = float(((pred - y) ** 2).sum().item() / (y ** 2).sum().item())
        if y_pn is not None and net.post_w is not None:
            pn = apply_post_norm(pred, net.post_w)
            pn_rel = float(((pn - y_pn) ** 2).sum().item() / (y_pn ** 2).sum().item())
            return raw_rel, pn_rel
        return raw_rel, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-text", required=True, help="hybrid text GGUF (down_proj already Q4_1)")
    ap.add_argument("--src-vl", default=None, help="optional hybrid VL GGUF (omit for text-only output)")
    ap.add_argument("--out-text", required=True)
    ap.add_argument("--out-vl", default=None, help="optional hybrid VL GGUF output (required if --src-vl is set)")
    ap.add_argument("--imatrix", required=True)
    ap.add_argument("--calib-dir", default=os.path.join(WORK_DIR, "calib_official"))
    ap.add_argument("--calib-x-dir", default=None, help="optional directory for ffn_norm-L.bin inputs (for sequential error-propagating calibration)")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=0, help="minibatch size per step (0 = full batch)")
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    ap.add_argument("--grad-clip", type=float, default=0.0)
    ap.add_argument("--split-grad-clip", action="store_true", help="clip grad norm separately per parameter group")
    ap.add_argument("--train-tokens", type=int, default=1536)
    ap.add_argument("--layers", default="0-51", help="comma-separated layer indices/ranges, e.g. 0-51 or 0-12")
    ap.add_argument("--auto-recompute-trits", action="store_true",
                    help="recompute gate/up trits after training and keep them only if validation MSE improves")
    ap.add_argument("--trit-ste", action="store_true",
                    help="also update continuous latent ternary gate/up weights with straight-through Adam")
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
                    help="use block-Cholesky GPTQ-aware ternary initialization for gate/up before QAT")
    ap.add_argument("--best-val-every", type=int, default=0,
                    help="evaluate validation every N steps and restore best checkpoint (0 = disabled)")
    ap.add_argument("--polish-steps", type=int, default=0,
                    help="Stage 2 scale/norm polish steps with frozen trits (kept only if val improves)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-copy", action="store_true")
    args = ap.parse_args()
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
        for src, dst in copy_pairs:
            os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
            if os.path.exists(dst):
                os.remove(dst)
            shutil.copyfile(src, dst)
        print(f"copied hybrid GGUF(s) in {time.time()-t0:.1f}s", flush=True)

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
        fixed_down = w_down_raw.reshape(out_size, -1).contiguous()
        del w_down_raw

        im_g = torch.from_numpy(imatrix[f"blk.{layer}.ffn_gate.weight"].astype(np.float32)).cuda()
        im_u = torch.from_numpy(imatrix[f"blk.{layer}.ffn_up.weight"].astype(np.float32)).cuda()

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
            ffn_norm_orig = torch.from_numpy(read_f32_tensor(args.out_text, hdr_out, f"blk.{layer}.ffn_norm.weight")).cuda()
            post_w0 = torch.from_numpy(read_f32_tensor(args.src_text, hdr_src, f"blk.{layer}.post_ffw_norm.weight")).cuda()
            y_tr_pn = apply_post_norm(y_tr, post_w0)
            y_va_pn = apply_post_norm(y_va, post_w0)

        smooth_powers = tuple(float(x) for x in args.smooth_powers.split(",") if x.strip())
        smooth_p = 0.0
        inv_s_init = None
        if args.auto_smooth_in:
            y_ref = y_va_pn if args.post_norm_loss else y_va
            smooth_p, (s_in, gate, up) = select_auto_smooth_in(
                x_tr_f, x_va_f, y_ref, w_gate_raw, w_up_raw, fixed_down.to(torch.bfloat16), im_g, im_u, post_w0, args.post_norm_loss,
                powers=smooth_powers,
            )
            inv_s_init = 1.0 / s_in
            if args.gptq_init:
                x_tr_s = x_tr_f / s_in[None, :]
                tg, ag = quantize_ternary_gptq_gpu(gate[2], x_tr_s)
                tu, au = quantize_ternary_gptq_gpu(up[2], x_tr_s)
                gate = (tg, ag, gate[2])
                up = (tu, au, up[2])
                del x_tr_s
        else:
            if args.gptq_init:
                tg, ag = quantize_ternary_gptq_gpu(w_gate_raw, x_tr_f)
                tu, au = quantize_ternary_gptq_gpu(w_up_raw, x_tr_f)
            else:
                tg, ag = quantize_ternary_gpu(w_gate_raw, im_g)
                tu, au = quantize_ternary_gpu(w_up_raw, im_u)
            gate = (tg, ag, w_gate_raw)
            up = (tu, au, w_up_raw)
            if args.train_norms:
                inv_s_init = torch.ones(hidden_size, device="cuda", dtype=torch.float32)
        del w_gate_raw, w_up_raw

        x_tr_in = x_tr_f if (inv_s_init is not None) else x_tr_f.to(torch.bfloat16)
        x_va_in = x_va_f if (inv_s_init is not None) else x_va_f.to(torch.bfloat16)

        net = HybridFFN(
            gate,
            up,
            fixed_down,
            trit_ste=args.trit_ste,
            trit_freeze_zeros=args.trit_freeze_zeros,
            inv_s_init=inv_s_init,
            post_w_init=post_w0 if need_norms else None,
            train_in_norm=args.train_norms,
            train_post_norm=args.train_post_norm and args.post_norm_loss,
        ).cuda()
        init_va = eval_rel(net, x_va_in, y_va, y_pn=y_va_pn)

        param_groups = [{"params": [net.log_gate, net.log_up], "lr": args.lr}]
        all_params = [net.log_gate, net.log_up]
        if args.trit_ste:
            trit_params = list(net.trit_float.parameters())
            param_groups.append({"params": trit_params, "lr": args.trit_lr})
            all_params.extend(trit_params)
        if net.inv_s is not None and net.inv_s.requires_grad:
            param_groups.append({"params": [net.inv_s], "lr": args.norm_lr})
            all_params.append(net.inv_s)
        if net.post_w is not None and net.post_w.requires_grad:
            param_groups.append({"params": [net.post_w], "lr": args.norm_lr})
            all_params.append(net.post_w)

        opt = torch.optim.Adam(param_groups)
        scheduler = None
        if args.lr_schedule == "cosine":
            min_lr = min(g["lr"] for g in param_groups)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.steps), eta_min=min_lr * 0.05)

        def metric_of(ev):
            return ev[1] if (args.post_norm_loss and ev[1] is not None) else ev[0]

        best_metric = metric_of(init_va)
        best_snap = None
        if args.best_val_every > 0:
            best_snap = (
                {"gate_proj": net.T_gate.clone(), "up_proj": net.T_up.clone()},
                net.log_gate.detach().clone(),
                net.log_up.detach().clone(),
                net.inv_s.detach().clone() if net.inv_s is not None else None,
                net.post_w.detach().clone() if net.post_w is not None else None,
            )

        perm_state = {"perm": None, "pos": 0}
        for step in range(args.steps):
            opt.zero_grad(set_to_none=True)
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
                    torch.nn.utils.clip_grad_norm_(all_params, args.grad_clip)
            opt.step()
            with torch.no_grad():
                if args.trit_ste:
                    for mod in ("gate_proj", "up_proj"):
                        net.trit_float[mod].clamp_(-3.0, 3.0)
                        if args.trit_freeze_zeros and net.trit_mask[mod] is not None:
                            net.trit_float[mod].mul_(net.trit_mask[mod])
                if net.inv_s is not None and net.inv_s.requires_grad:
                    net.inv_s.clamp_(0.05, 20.0)
                if net.post_w is not None and net.post_w.requires_grad:
                    net.post_w.clamp_(1e-3, 50.0)
            if scheduler is not None:
                scheduler.step()
            if args.best_val_every > 0 and ((step + 1) % args.best_val_every == 0 or step == args.steps - 1):
                cur_ev = eval_rel(net, x_va_in, y_va, y_pn=y_va_pn)
                cur_m = metric_of(cur_ev)
                if cur_m < best_metric:
                    best_metric = cur_m
                    if args.trit_ste:
                        snap_t = {}
                        for mod in ("gate_proj", "up_proj"):
                            tq = torch.clamp(torch.round(net.trit_float[mod].detach()), -1.0, 1.0)
                            if args.trit_freeze_zeros and net.trit_mask[mod] is not None:
                                tq.mul_(net.trit_mask[mod])
                            snap_t[mod] = tq.to(torch.int8).clone()
                    else:
                        snap_t = {"gate_proj": net.T_gate.clone(), "up_proj": net.T_up.clone()}
                    best_snap = (
                        snap_t,
                        net.log_gate.detach().clone(),
                        net.log_up.detach().clone(),
                        net.inv_s.detach().clone() if net.inv_s is not None else None,
                        net.post_w.detach().clone() if net.post_w is not None else None,
                    )

        if best_snap is not None:
            frozen_trits, lg_s, lu_s, is_s, pw_s = best_snap
            with torch.no_grad():
                net.log_gate.copy_(lg_s)
                net.log_up.copy_(lu_s)
                if net.inv_s is not None and is_s is not None:
                    net.inv_s.copy_(is_s)
                if net.post_w is not None and pw_s is not None:
                    net.post_w.copy_(pw_s)
        else:
            if args.trit_ste:
                frozen_trits = {}
                for mod in ("gate_proj", "up_proj"):
                    tq = torch.clamp(torch.round(net.trit_float[mod].detach()), -1.0, 1.0)
                    if args.trit_freeze_zeros and net.trit_mask[mod] is not None:
                        tq.mul_(net.trit_mask[mod])
                    frozen_trits[mod] = tq.to(torch.int8)
            else:
                frozen_trits = {"gate_proj": net.T_gate, "up_proj": net.T_up}

        final_va = eval_rel(net, x_va_in, y_va, y_pn=y_va_pn, frozen_trits=frozen_trits)

        if args.polish_steps > 0:
            pre_m = metric_of(final_va)
            pre_lg = net.log_gate.detach().clone()
            pre_lu = net.log_up.detach().clone()
            pre_is = net.inv_s.detach().clone() if net.inv_s is not None else None
            pre_pw = net.post_w.detach().clone() if net.post_w is not None else None
            ppgs = [{"params": [net.log_gate, net.log_up], "lr": args.lr * 0.5}]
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
            pol_va = eval_rel(net, x_va_in, y_va, y_pn=y_va_pn, frozen_trits=frozen_trits)
            if metric_of(pol_va) < pre_m:
                final_va = pol_va
            else:
                with torch.no_grad():
                    net.log_gate.copy_(pre_lg)
                    net.log_up.copy_(pre_lu)
                    if net.inv_s is not None and pre_is is not None:
                        net.inv_s.copy_(pre_is)
                    if net.post_w is not None and pre_pw is not None:
                        net.post_w.copy_(pre_pw)

        layer_flips = 0
        layer_trits = 0
        out_gate = frozen_trits["gate_proj"].float()
        out_up = frozen_trits["up_proj"].float()
        if args.trit_ste:
            layer_flips += int((frozen_trits["gate_proj"] != net.T_gate).sum().item())
            layer_flips += int((frozen_trits["up_proj"] != net.T_up).sum().item())
            layer_trits += frozen_trits["gate_proj"].numel() + frozen_trits["up_proj"].numel()

        out_ev = final_va
        use_recomputed = False
        if args.auto_recompute_trits:
            a_gate = torch.exp(net.log_gate).detach().half().float()
            a_up = torch.exp(net.log_up).detach().half().float()
            T_gate_new = torch.clamp(torch.round(gate[2] * torch.where(a_gate > 0, 1.0 / a_gate, torch.zeros_like(a_gate))[..., None]), -1.0, 1.0)
            T_up_new = torch.clamp(torch.round(up[2] * torch.where(a_up > 0, 1.0 / a_up, torch.zeros_like(a_up))[..., None]), -1.0, 1.0)
            net_re = HybridFFN(
                gate, up, fixed_down,
                gate_trits=T_gate_new, up_trits=T_up_new,
                inv_s_init=net.inv_s.detach() if net.inv_s is not None else None,
                post_w_init=net.post_w.detach() if net.post_w is not None else None,
            ).cuda()
            net_re.log_gate.data.copy_(net.log_gate.data)
            net_re.log_up.data.copy_(net.log_up.data)
            re_ev = eval_rel(net_re, x_va_in, y_va, y_pn=y_va_pn)
            if metric_of(re_ev) < metric_of(final_va):
                out_gate = T_gate_new
                out_up = T_up_new
                out_ev = re_ev
                use_recomputed = True
            del net_re, T_gate_new, T_up_new, a_gate, a_up

        for mod, T, loga in (("gate_proj", out_gate, net.log_gate), ("up_proj", out_up, net.log_up)):
            key = f"blk.{layer}.ffn_{'gate' if mod == 'gate_proj' else 'up'}.weight"
            a16 = torch.exp(loga).detach().half().float()
            write_projection(files, key, T, a16)
        if net.inv_s is not None and (args.train_norms or smooth_p > 0.0):
            gamma_new = ffn_norm_orig * net.inv_s.detach()
            write_f32_tensor(files, f"blk.{layer}.ffn_norm.weight", gamma_new)
        if net.post_w is not None and net.post_w.requires_grad:
            write_f32_tensor(files, f"blk.{layer}.post_ffw_norm.weight", net.post_w.detach())

        init_vas.append(init_va[0])
        final_vas.append(out_ev[0])
        if init_va[1] is not None and out_ev[1] is not None:
            init_pns.append(init_va[1])
            final_pns.append(out_ev[1])
        total_flips += layer_flips
        total_trits += layer_trits
        flip_msg = f" flips={100.0 * layer_flips / layer_trits:.2f}%" if args.trit_ste and layer_trits else ""
        pn_msg = f" pn {init_va[1]:.4f}->{out_ev[1]:.4f}" if (init_va[1] is not None and out_ev[1] is not None) else ""
        sm_msg = f" sm={smooth_p:.2f}" if args.auto_smooth_in else ""
        print(
            f"layer {layer:2d}: val rel {init_va[0]:.4f} -> {final_va[0]:.4f}"
            + pn_msg
            + (f" (recomputed {out_ev[0]:.4f}, used={use_recomputed})" if args.auto_recompute_trits else "")
            + flip_msg
            + sm_msg
            + f"  {time.time()-tl:.1f}s",
            flush=True,
        )
        del gate, up, fixed_down, frozen_trits, net, x_tr_f, x_va_f, x_tr_in, x_va_in, y_tr, y_va, x_all, y_all
        torch.cuda.empty_cache()

    shards.close()
    flip_sum = f", total_flips={100.0 * total_flips / total_trits:.2f}%" if args.trit_ste and total_trits else ""
    pn_sum = f", mean pn {np.mean(init_pns):.4f} -> {np.mean(final_pns):.4f}" if init_pns else ""
    print(f"all done in {time.time()-t0:.1f}s (mean val rel {np.mean(init_vas):.4f} -> {np.mean(final_vas):.4f}{pn_sum}{flip_sum})", flush=True)


if __name__ == "__main__":
    main()
