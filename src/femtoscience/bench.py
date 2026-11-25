"""CUDA MoE parity check (F.grouped_mm + autocast bf16) and single/multi-GPU DDP throughput benchmark."""

from __future__ import annotations

import argparse
import contextlib
import copy
import os
import time
import tomllib
from collections import Counter
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
from torch.nn.parallel import DistributedDataParallel as DDP

from femtoscience.data.loader import (
    MultiDomainDataLoader,
    PrefetchingMultiDomainLoader,
    compute_position_and_doc_ids,
    compute_position_ids,
)
from femtoscience.model import FemtoScienceMoE, ModelConfig, MoELayer, RMSNorm, chunked_linear_cross_entropy
from femtoscience.optim import build_optimizer


def check_grouped_mm_parity(device: torch.device) -> None:
    torch.manual_seed(42)
    cfg = ModelConfig(
        vocab_size=256,
        d_model=256,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        n_experts=16,
        top_k=4,
        d_ff_dense=512,
        d_ff_shared=256,
        d_ff_expert=128,
        seq_len=128,
        use_grouped_mm=True,
    )
    moe_gmm = MoELayer(cfg).to(device=device, dtype=torch.bfloat16)
    moe_ref = copy.deepcopy(moe_gmm)
    moe_ref.use_grouped_mm = False
    # Force empty experts on slots 0..3 to test zero-token edge case
    moe_gmm.e_bias[:4] = -100.0
    moe_ref.e_bias[:4] = -100.0

    x1 = torch.randn(2, 64, cfg.d_model, device=device, dtype=torch.bfloat16, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)

    y_gmm, aux1 = moe_gmm(x1)
    y_ref, aux2 = moe_ref(x2)
    (y_gmm.sum() + aux1).backward()
    (y_ref.sum() + aux2).backward()

    fwd_diff = (y_gmm - y_ref).abs().max().item()
    xgrad_diff = (x1.grad - x2.grad).abs().max().item()
    w1grad_diff = (moe_gmm.w1.grad - moe_ref.w1.grad).abs().max().item()
    w2grad_diff = (moe_gmm.w2.grad - moe_ref.w2.grad).abs().max().item()
    print(
        f"[Parity bf16 F.grouped_mm vs loop] max_abs_diff: "
        f"fwd={fwd_diff:.4e} x_grad={xgrad_diff:.4e} w1_grad={w1grad_diff:.4e} w2_grad={w2grad_diff:.4e}"
    )

    # Check autocast fast paths: RMSNorm preserves bf16, and fp32 residual -> F.grouped_mm under autocast
    norm = RMSNorm(cfg.d_model).to(device=device)
    moe_fp32 = MoELayer(cfg).to(device=device)
    moe_fp32_ref = copy.deepcopy(moe_fp32)
    moe_fp32_ref.use_grouped_mm = False
    x_bf16 = torch.randn(2, 64, cfg.d_model, device=device, dtype=torch.bfloat16)
    x_fp32_a = torch.randn(2, 64, cfg.d_model, device=device, dtype=torch.float32, requires_grad=True)
    x_fp32_b = x_fp32_a.detach().clone().requires_grad_(True)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        norm_out = norm(x_bf16)
        assert norm_out.dtype == torch.bfloat16, f"Expected bf16 from RMSNorm, got {norm_out.dtype}"
        ya, aa = moe_fp32(x_fp32_a)
        yb, ab = moe_fp32_ref(x_fp32_b)
    (ya.sum() + aa).backward()
    (yb.sum() + ab).backward()
    ac_fwd = (ya - yb).abs().max().item()
    ac_w1 = (moe_fp32.w1.grad - moe_fp32_ref.w1.grad).abs().max().item()
    print(f"[Autocast bf16 check] RMSNorm_dtype={norm_out.dtype} | gmm_vs_ref fwd={ac_fwd:.4e} w1_grad={ac_w1:.4e}")


def check_chunked_ce_parity(device: torch.device) -> None:
    torch.manual_seed(42)
    n_tok, d_model, vocab = 512, 256, 2048
    x_ref = torch.randn(n_tok, d_model, device=device, dtype=torch.float32, requires_grad=True)
    w_ref = torch.randn(vocab, d_model, device=device, dtype=torch.float32, requires_grad=True)
    x_chk = x_ref.detach().clone().requires_grad_(True)
    w_chk = w_ref.detach().clone().requires_grad_(True)
    targets = torch.randint(0, vocab, (n_tok,), device=device)
    targets[::11] = -100

    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = F.linear(x_ref, w_ref)
        loss_ref = F.cross_entropy(logits.float(), targets, ignore_index=-100)
        loss_chk = chunked_linear_cross_entropy(x_chk, w_chk, targets, ignore_index=-100, chunk_size=128)
    loss_ref.backward()
    loss_chk.backward()

    loss_diff = (loss_ref - loss_chk).abs().item()
    dx_diff = (x_ref.grad - x_chk.grad).abs().max().item()
    dw_diff = (w_ref.grad - w_chk.grad).abs().max().item()
    print(f"[Parity ChunkedLinearCE bf16] max_abs_diff: loss={loss_diff:.4e} dx={dx_diff:.4e} dw={dw_diff:.4e}")


def check_sdpa_speed(device: torch.device) -> None:
    B, H, H_kv, T, D = 4, 16, 4, 4096, 64
    q = torch.randn(B, H, T, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(B, H_kv, T, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(B, H_kv, T, D, device=device, dtype=torch.bfloat16, requires_grad=True)
    for use_gqa in (True, False):
        t0 = 0.0
        for step in range(7):
            if step == 2:
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
            q.grad = k.grad = v.grad = None
            if use_gqa:
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
            else:
                rep = H // H_kv
                out = F.scaled_dot_product_attention(
                    q, k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1), is_causal=True, enable_gqa=False
                )
            out.sum().backward()
        torch.cuda.synchronize(device)
        ms = (time.perf_counter() - t0) / 5.0 * 1000.0
        print(f"[SDPA B={B} H={H}/{H_kv} T={T} D={D}] enable_gqa={use_gqa!s:5s} -> {ms:6.2f} ms (fwd+bwd)")
    del q, k, v
    torch.cuda.empty_cache()


def check_graph_breaks(preset: str, device: torch.device) -> None:
    torch._dynamo.reset()
    cfg = ModelConfig.from_toml(Path("configs/models.toml"), preset)
    model = FemtoScienceMoE(cfg).to(device)
    model.train()
    x = torch.randint(0, cfg.vocab_size, (2, 256), device=device)
    y = torch.randint(0, cfg.vocab_size, (2, 256), device=device)
    pos = compute_position_ids(x, eos_id=65281)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        exp = torch._dynamo.explain(model)(x, targets=y, position_ids=pos, eos_id=65281)
    reasons = Counter()
    for br in exp.break_reasons:
        msg = str(getattr(br, "reason", br)).strip().splitlines()[0]
        ustack = getattr(br, "user_stack", None)
        loc = ""
        if ustack:
            last = ustack[-1]
            fname = str(getattr(last, "filename", "?")).split("/")[-1]
            loc = f" @ {fname}:{getattr(last, 'lineno', '?')}"
        reasons[f"{msg}{loc}"] += 1
    print(f"[Dynamo explain {preset}] graphs={exp.graph_count} breaks={exp.graph_break_count}")
    for reason, cnt in reasons.most_common(15):
        print(f"  x{cnt}: {reason}")
    del model, x, y, pos, exp
    torch._dynamo.reset()
    torch.cuda.empty_cache()


def bench_preset(
    preset: str,
    *,
    batch_size: int,
    seq_len: int,
    grad_accum: int = 1,
    use_compile: bool,
    device: torch.device,
    ddp: bool = False,
    local_rank: int = 0,
    rank: int = 0,
    world_size: int = 1,
    warmup: int = 5,
    iters: int = 10,
    data_root: Path | None = None,
    data_config: Path = Path("configs/data_mix.toml"),
    doc_mask: bool = False,
) -> None:
    if use_compile:
        torch._dynamo.reset()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    cfg = ModelConfig.from_toml(Path("configs/models.toml"), preset, seq_len=seq_len)
    raw_model = FemtoScienceMoE(cfg).to(device)
    opt = build_optimizer(raw_model, lr=3e-4, muon_lr=1e-3, optimizer_type="muon_adamw")
    fn: torch.nn.Module = torch.compile(raw_model) if use_compile else raw_model
    if ddp and world_size > 1:
        fn = DDP(fn, device_ids=[local_rank])
        fn.register_comm_hook(state=None, hook=default_hooks.bf16_compress_hook)

    total_bench_steps = warmup + iters + 3
    if data_root is not None:
        weights = tomllib.loads(data_config.read_text())["stages"]["stage1_pretrain"]["weights"]
        loader = MultiDomainDataLoader(
            data_root, weights, batch_size=batch_size, seq_len=seq_len, seed=42, rank=rank, world_size=world_size
        )
        prefetcher: PrefetchingMultiDomainLoader | None = PrefetchingMultiDomainLoader(
            loader,
            start_step=0,
            max_steps=total_bench_steps,
            grad_accum=grad_accum,
            max_prefetch=4,
            pin_memory=True,
        )
        eos_id = loader.eos_id
    else:
        prefetcher = None
        eos_id = None
        x_syn = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device=device)
        y_syn = torch.randint(0, cfg.vocab_size, (batch_size, seq_len), device=device)
        pos_syn, doc_syn = compute_position_and_doc_ids(x_syn, eos_id=65281)

    pcounts = cfg.param_counts()
    gpu_toks_per_step = batch_size * seq_len * grad_accum
    cluster_toks_per_step = gpu_toks_per_step * world_size

    def _next_micro(step_idx: int, micro_idx: int):
        if prefetcher is not None:
            if doc_mask:
                return prefetcher.next_batch(step_idx, micro_step=micro_idx, device=device, return_doc_ids=True)
            xb, yb, pb = prefetcher.next_batch(step_idx, micro_step=micro_idx, device=device)
            return xb, yb, pb, None
        return x_syn, y_syn, pos_syn, (doc_syn if doc_mask else None)

    try:
        fn.train()
        for step in range(warmup):
            opt.zero_grad(set_to_none=True)
            for micro in range(grad_accum):
                xb, yb, pb, db = _next_micro(step, micro)
                sync_ctx = fn.no_sync() if (ddp and world_size > 1 and micro < grad_accum - 1) else contextlib.nullcontext()
                with sync_ctx:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        loss = fn(xb, targets=yb, position_ids=pb, eos_id=eos_id, doc_ids=db)["loss"] / grad_accum
                    loss.backward()
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            opt.step()
            raw_model.update_moe_biases(return_stats=False)

        torch.cuda.synchronize(device)
        if ddp and world_size > 1:
            dist.barrier()
        t_start = time.perf_counter()
        for step in range(warmup, warmup + iters):
            opt.zero_grad(set_to_none=True)
            for micro in range(grad_accum):
                xb, yb, pb, db = _next_micro(step, micro)
                sync_ctx = fn.no_sync() if (ddp and world_size > 1 and micro < grad_accum - 1) else contextlib.nullcontext()
                with sync_ctx:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        loss = fn(xb, targets=yb, position_ids=pb, eos_id=eos_id, doc_ids=db)["loss"] / grad_accum
                    loss.backward()
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            opt.step()
            raw_model.update_moe_biases(return_stats=(step == warmup + iters - 1))
        torch.cuda.synchronize(device)
        dt = (time.perf_counter() - t_start) / iters

        fwd_bwd_acc = 0.0
        opt_acc = 0.0
        for step in range(warmup + iters, total_bench_steps):
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            for micro in range(grad_accum):
                xb, yb, pb, db = _next_micro(step, micro)
                sync_ctx = fn.no_sync() if (ddp and world_size > 1 and micro < grad_accum - 1) else contextlib.nullcontext()
                with sync_ctx:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        loss = fn(xb, targets=yb, position_ids=pb, eos_id=eos_id, doc_ids=db)["loss"] / grad_accum
                    loss.backward()
            torch.cuda.synchronize(device)
            t1 = time.perf_counter()
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            opt.step()
            raw_model.update_moe_biases(return_stats=False)
            torch.cuda.synchronize(device)
            t2 = time.perf_counter()
            fwd_bwd_acc += t1 - t0
            opt_acc += t2 - t1
    finally:
        if prefetcher is not None:
            prefetcher.close()

    fb_ms = (fwd_bwd_acc / 3) * 1000
    opt_ms = (opt_acc / 3) * 1000
    gpu_tok_s = gpu_toks_per_step / dt
    cluster_tok_s = cluster_toks_per_step / dt
    tflops_gpu = (6.0 * pcounts["active_non_emb"] * gpu_tok_s) / 1e12
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    mode_tag = "real" if data_root is not None else "syn"
    if rank == 0:
        print(
            f"[Bench {preset:14s} ws={world_size} B={batch_size} GA={grad_accum} T={seq_len} compile={use_compile!s:5s} data={mode_tag}] "
            f"step_ms={dt*1000:6.1f} (fb_sync={fb_ms:5.1f} opt_sync={opt_ms:5.1f}) | "
            f"cluster_tok/s={cluster_tok_s:9,.0f} ({gpu_tok_s:7,.0f}/gpu) | "
            f"TFLOP/s/gpu={tflops_gpu:5.1f} | peak_vram={peak_gb:5.2f} GB",
            flush=True,
        )


def _parse_batch_ga(args: argparse.Namespace, preset: str) -> list[tuple[int, int]]:
    if args.batch_ga:
        pairs: list[tuple[int, int]] = []
        for item in args.batch_ga:
            b_str, ga_str = item.split(":")
            pairs.append((int(b_str), int(ga_str)))
        return pairs
    default_bs = 8 if preset == "ablation_moe" else 4
    bs_list = args.batch_sizes if args.batch_sizes is not None else [default_bs]
    return [(b, args.grad_accum) for b in bs_list]


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark FemtoScience MoE throughput and parity")
    parser.add_argument("--presets", nargs="+", default=["ablation_moe", "femtoscience_1b_moe"])
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=None)
    parser.add_argument("--batch-ga", nargs="+", type=str, default=None, help="Pairs like 8:4 16:2 32:1")
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--data-config", type=Path, default=Path("configs/data_mix.toml"))
    parser.add_argument("--check-graph-breaks", action="store_true")
    parser.add_argument("--doc-mask", action="store_true")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--ddp", action="store_true")
    parser.add_argument("--compile-only", action="store_true")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available for benchmark")
    torch.set_float32_matmul_precision("high")

    world_size = int(os.environ.get("WORLD_SIZE", "1")) if args.ddp else 1
    rank = int(os.environ.get("RANK", "0")) if args.ddp else 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0")) if args.ddp else 0
    if args.ddp and world_size > 1:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
    dev = torch.device("cuda", local_rank)

    if rank == 0:
        props = torch.cuda.get_device_properties(dev)
        print(
            f"GPU: {props.name} | SM={props.major}.{props.minor} | VRAM={props.total_memory / (1024**3):.1f} GB | "
            f"torch={torch.__version__} | cuda={torch.version.cuda} | world_size={world_size}",
            flush=True,
        )
        check_grouped_mm_parity(dev)
        check_chunked_ce_parity(dev)
        check_sdpa_speed(dev)
        if args.check_graph_breaks:
            for preset in args.presets:
                check_graph_breaks(preset, dev)
    if args.ddp and world_size > 1:
        dist.barrier()

    compile_modes = (True,) if args.compile_only else (False, True)
    for use_compile in compile_modes:
        for preset in args.presets:
            default_seq = 2048 if preset == "ablation_moe" else 4096
            seq = args.seq_len if args.seq_len is not None else default_seq
            for bs, ga in _parse_batch_ga(args, preset):
                try:
                    bench_preset(
                        preset,
                        batch_size=bs,
                        seq_len=seq,
                        grad_accum=ga,
                        use_compile=use_compile,
                        device=dev,
                        ddp=args.ddp,
                        local_rank=local_rank,
                        rank=rank,
                        world_size=world_size,
                        warmup=args.warmup,
                        iters=args.iters,
                        data_root=args.data_root,
                        data_config=args.data_config,
                        doc_mask=args.doc_mask,
                    )
                except torch.OutOfMemoryError:
                    if rank == 0:
                        print(
                            f"[Bench {preset:14s} ws={world_size} B={bs} GA={ga} T={seq} compile={use_compile!s:5s}] OOM",
                            flush=True,
                        )
                    torch.cuda.empty_cache()
                if args.ddp and world_size > 1:
                    dist.barrier()

    if dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
