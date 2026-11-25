"""Minimal, efficient DDP + bf16 + torch.compile training loop for FemtoScience MoE."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import signal
import time
import tomllib
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
from torch.nn.parallel import DistributedDataParallel as DDP

from femtoscience.data.loader import MultiDomainDataLoader, PrefetchingMultiDomainLoader
from femtoscience.eval import evaluate_domains, format_eval_table
from femtoscience.model import FemtoScienceMoE, ModelConfig, _build_doc_mask
from femtoscience.optim import build_optimizer, wsd_lr_multiplier
from femtoscience.tokenizer import FemtoScienceTokenizer


def _setup_dist() -> tuple[int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
    else:
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    return rank, local_rank, world_size, device


def _save_checkpoint(
    path: Path,
    *,
    step: int,
    raw_model: FemtoScienceMoE,
    optimizer: torch.optim.Optimizer,
    args_dict: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pt.tmp")
    payload = {
        "step": step,
        "model_cfg": dataclasses.asdict(raw_model.cfg),
        "model": raw_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "args": args_dict,
    }
    torch.save(payload, tmp)
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FemtoScience MoE")
    parser.add_argument("--model-config", type=Path, default=Path("configs/models.toml"))
    parser.add_argument("--model-preset", type=str, default="femtoscience_1b_moe")
    parser.add_argument("--data-config", type=Path, default=Path("configs/data_mix.toml"))
    parser.add_argument("--stage", type=str, default="ablation_2b")
    parser.add_argument("--eval-stage", type=str, default=None)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, required=True)

    parser.add_argument("--max-steps", type=int, default=1000)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--decay-steps", type=int, default=100)
    parser.add_argument("--decay-type", choices=["1_minus_sqrt", "cosine", "linear"], default="1_minus_sqrt")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--vocab-size", type=int, default=None)

    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--muon-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--optimizer", choices=["muon_adamw", "adamw"], default="muon_adamw")
    parser.add_argument("--attn-gate", choices=["elementwise", "headwise", "none"], default=None)
    parser.add_argument("--no-mtp", action="store_true")
    parser.add_argument("--no-qk-norm", action="store_true")
    parser.add_argument("--no-grouped-mm", action="store_true")
    parser.add_argument("--doc-mask", action="store_true", help="Enable FlexAttention block-diagonal document masking")
    parser.add_argument("--moe-bias-lr", type=float, default=None)
    parser.add_argument("--seq-aux-alpha", type=float, default=None)
    parser.add_argument("--min-lr-ratio", type=float, default=0.0)
    parser.add_argument("--reset-optimizer", action="store_true")
    parser.add_argument("--reset-step", action="store_true")

    parser.add_argument("--eval-interval", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=16)
    parser.add_argument("--save-interval", type=int, default=500)
    parser.add_argument("--latest-interval", type=int, default=0)
    parser.add_argument("--log-interval", type=int, default=10)
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint or 'auto'")
    parser.add_argument("--init-from", type=Path, default=None, help="Fallback checkpoint for stage transitions")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--wandb", action="store_true")
    parser.add_argument("--wandb-project", type=str, default="femtoscience")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.data_root = Path(os.path.expandvars(str(args.data_root)))
    args.run_dir = Path(os.path.expandvars(str(args.run_dir)))
    if args.tokenizer is not None:
        args.tokenizer = Path(os.path.expandvars(str(args.tokenizer)))
    if args.init_from is not None:
        args.init_from = Path(os.path.expandvars(str(args.init_from)))

    rank, local_rank, world_size, device = _setup_dist()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    is_master = rank == 0
    torch.manual_seed(args.seed + rank)

    stop_requested = False

    def _handle_sig(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        if is_master:
            print(f"\n[signal {signum}] Graceful checkpoint stop requested...", flush=True)

    signal.signal(signal.SIGUSR1, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    no_grouped_mm = args.no_grouped_mm or (
        device.type == "cuda" and torch.cuda.get_device_capability(device)[0] < 8
    )
    cfg = ModelConfig.from_toml(
        args.model_config,
        args.model_preset,
        seq_len=args.seq_len,
        vocab_size=args.vocab_size,
        attn_gate=args.attn_gate,
        use_mtp=False if args.no_mtp else None,
        qk_norm=False if args.no_qk_norm else None,
        use_grouped_mm=False if no_grouped_mm else None,
        moe_bias_lr=args.moe_bias_lr,
        seq_aux_alpha=args.seq_aux_alpha,
    )
    data_cfg = tomllib.loads(args.data_config.read_text())
    weights = data_cfg["stages"][args.stage]["weights"]
    eval_weights = data_cfg["stages"][args.eval_stage or args.stage]["weights"]

    loader = MultiDomainDataLoader(
        args.data_root,
        weights,
        batch_size=args.batch_size,
        seq_len=cfg.seq_len,
        seed=args.seed,
        rank=rank,
        world_size=world_size,
    )
    tokenizer = FemtoScienceTokenizer.load(args.tokenizer) if args.tokenizer else None

    raw_model = FemtoScienceMoE(cfg).to(device)
    optimizer = build_optimizer(
        raw_model,
        lr=args.lr,
        muon_lr=args.muon_lr,
        weight_decay=args.weight_decay,
        optimizer_type=args.optimizer,
    )

    start_step = 0
    resume_path: Path | None = None
    is_init_fallback = False
    if args.resume == "auto":
        cand = args.run_dir / "latest.pt"
        if cand.exists():
            resume_path = cand
        elif args.init_from is not None:
            resume_path = args.init_from
            is_init_fallback = True
    elif args.resume:
        resume_path = Path(args.resume)
    elif args.init_from is not None:
        resume_path = args.init_from
        is_init_fallback = True

    apply_reset = is_init_fallback or (args.resume != "auto")
    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        raw_model.load_state_dict(ckpt["model"])
        if not (apply_reset and args.reset_optimizer):
            optimizer.load_state_dict(ckpt["optimizer"])
            for g in optimizer.param_groups:
                if g.get("use_muon", False):
                    g["base_muon_lr"] = args.muon_lr
                else:
                    g["base_lr"] = args.lr
        start_step = 0 if (apply_reset and args.reset_step) else int(ckpt["step"])
        if is_master:
            print(
                f"Resumed from {resume_path} at step {start_step} (reset_opt={apply_reset and args.reset_optimizer})",
                flush=True,
            )

    model: torch.nn.Module = raw_model
    if args.compile and device.type == "cuda":
        model = torch.compile(model)
    if world_size > 1:
        model = DDP(model, device_ids=[local_rank] if device.type == "cuda" else None)
        if device.type == "cuda":
            model.register_comm_hook(state=None, hook=default_hooks.bf16_compress_hook)

    pcounts = raw_model.cfg.param_counts()
    if is_master:
        args.run_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"FemtoScienceMoE preset={args.model_preset} device={device} world_size={world_size} "
            f"total_params={pcounts['total']/1e6:.2f}M active_compute={pcounts['active_compute']/1e6:.2f}M "
            f"opt={args.optimizer} mtp={cfg.use_mtp} gate={cfg.attn_gate}",
            flush=True,
        )

    wb_run = None
    if is_master and args.wandb:
        import wandb

        wb_run = wandb.init(
            project=args.wandb_project,
            name=args.run_name or f"{args.model_preset}-{args.stage}",
            dir=str(args.run_dir),
            config={**dataclasses.asdict(cfg), **vars(args), "param_counts": pcounts},
        )

    stable_steps = max(0, args.max_steps - args.warmup_steps - args.decay_steps)
    amp_enabled = device.type == "cuda"
    metrics_path = args.run_dir / "metrics.jsonl"
    tokens_per_step = args.batch_size * cfg.seq_len * args.grad_accum * world_size
    args_serializable = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}

    stop_check_interval = min(10, max(1, args.log_interval))
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_log = time.perf_counter()
    steps_since_log = 0

    model.train()
    with PrefetchingMultiDomainLoader(
        loader,
        start_step=start_step,
        max_steps=args.max_steps,
        grad_accum=args.grad_accum,
        max_prefetch=4,
        pin_memory=(device.type == "cuda"),
    ) as prefetcher:
        for step in range(start_step, args.max_steps):
            mult = wsd_lr_multiplier(
                step,
                warmup_steps=args.warmup_steps,
                stable_steps=stable_steps,
                decay_steps=args.decay_steps,
                min_lr_ratio=args.min_lr_ratio,
                decay_type=args.decay_type,
            )
            for g in optimizer.param_groups:
                if g.get("use_muon", False):
                    g["muon_lr"] = g["base_muon_lr"] * mult
                else:
                    g["lr"] = g["base_lr"] * mult

            optimizer.zero_grad(set_to_none=True)
            loss_acc = torch.zeros((), device=device, dtype=torch.float32)
            ce_acc = torch.zeros((), device=device, dtype=torch.float32)
            mtp_acc = torch.zeros((), device=device, dtype=torch.float32)
            aux_acc = torch.zeros((), device=device, dtype=torch.float32)

            for micro in range(args.grad_accum):
                if args.doc_mask:
                    x, y, pos_ids, doc_ids = prefetcher.next_batch(
                        step, micro_step=micro, device=device, return_doc_ids=True
                    )
                    block_mask, attn_mask = _build_doc_mask(doc_ids)
                    if raw_model.mtp is not None and x.shape[1] > 1:
                        mtp_block_mask, mtp_attn_mask = _build_doc_mask(doc_ids[:, :-1])
                    else:
                        mtp_block_mask, mtp_attn_mask = None, None
                else:
                    x, y, pos_ids = prefetcher.next_batch(step, micro_step=micro, device=device)
                    doc_ids = None
                    block_mask, attn_mask = None, None
                    mtp_block_mask, mtp_attn_mask = None, None
                sync_ctx = (
                    model.no_sync()
                    if (world_size > 1 and micro < args.grad_accum - 1)
                    else torch.enable_grad()
                )
                with sync_ctx:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                        out = model(
                            x,
                            targets=y,
                            position_ids=pos_ids,
                            eos_id=loader.eos_id,
                            doc_ids=doc_ids,
                            block_mask=block_mask,
                            attn_mask=attn_mask,
                            mtp_block_mask=mtp_block_mask,
                            mtp_attn_mask=mtp_attn_mask,
                        )
                        loss = out["loss"] / args.grad_accum
                    loss.backward()

                loss_acc = loss_acc + out["loss"].detach().float()
                ce_acc = ce_acc + out["ce_loss"]
                mtp_acc = mtp_acc + out["mtp_loss"]
                aux_acc = aux_acc + out["aux_loss"]

            grad_norm_t = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
            optimizer.step()

            next_step = step + 1
            steps_since_log += 1
            should_log = (
                (next_step % args.log_interval == 0)
                or (next_step == args.max_steps)
                or (step == start_step)
            )
            moe_stats = raw_model.update_moe_biases(return_stats=should_log)

            if should_log:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                dt = max(1e-6, time.perf_counter() - t_log)
                t_log = time.perf_counter()

                metrics_vec = torch.stack([loss_acc, ce_acc, mtp_acc, aux_acc]) / args.grad_accum
                if world_size > 1:
                    dist.all_reduce(metrics_vec, op=dist.ReduceOp.AVG)
                g_loss, g_ce, g_mtp, g_aux = metrics_vec.tolist()
                grad_norm = float(grad_norm_t.item())
                window_tokens = steps_since_log * tokens_per_step
                tok_s = window_tokens / dt
                est_flops = 6.0 * pcounts["active_non_emb"] * window_tokens
                tflops_s = est_flops / dt / 1e12
                steps_since_log = 0

                if is_master:
                    rec = {
                        "step": next_step,
                        "tokens_seen": next_step * tokens_per_step,
                        "loss": g_loss,
                        "ce_loss": g_ce,
                        "mtp_loss": g_mtp,
                        "aux_loss": g_aux,
                        "lr": args.lr * mult,
                        "muon_lr": args.muon_lr * mult,
                        "grad_norm": grad_norm,
                        "tok_per_sec": tok_s,
                        "tflops_est": tflops_s,
                        **moe_stats,
                    }
                    with metrics_path.open("a") as f:
                        f.write(json.dumps(rec) + "\n")
                    print(
                        f"step {next_step:6d}/{args.max_steps} | loss={g_loss:.4f} ce={g_ce:.4f} "
                        f"mtp={g_mtp:.4f} gnorm={grad_norm:.2f} lr={args.lr * mult:.2e} "
                        f"maxVio={moe_stats['moe_max_vio']:.3f} tok/s={tok_s:,.0f}",
                        flush=True,
                    )
                    if wb_run is not None:
                        wb_run.log(rec, step=next_step)

            did_eval_or_save = False
            if args.eval_interval > 0 and (next_step % args.eval_interval == 0 or next_step == args.max_steps):
                if is_master:
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    eval_res = evaluate_domains(
                        raw_model,
                        data_root=args.data_root,
                        weights=eval_weights,
                        batch_size=args.batch_size,
                        seq_len=cfg.seq_len,
                        max_batches=args.eval_batches,
                        device=device,
                        tokenizer=tokenizer,
                        doc_mask=args.doc_mask,
                    )
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    print(f"\n[Eval @ step {next_step}]\n{format_eval_table(eval_res)}\n", flush=True)
                    with metrics_path.open("a") as f:
                        f.write(json.dumps({"step": next_step, "eval": eval_res}) + "\n")
                    if wb_run is not None:
                        flat = {f"val/{d}_{k}": v for d, m in eval_res.items() for k, v in m.items()}
                        wb_run.log(flat, step=next_step)
                if world_size > 1:
                    dist.barrier()
                did_eval_or_save = True

            scheduled_save = (
                (args.latest_interval > 0 and next_step % args.latest_interval == 0)
                or (args.save_interval > 0 and next_step % args.save_interval == 0)
                or next_step == args.max_steps
            )
            if world_size > 1:
                stop_now = False
                if scheduled_save or (next_step % stop_check_interval == 0):
                    stop_t = torch.tensor(1 if stop_requested else 0, device=device, dtype=torch.int32)
                    dist.all_reduce(stop_t, op=dist.ReduceOp.MAX)
                    stop_now = bool(stop_t.item())
            else:
                stop_now = stop_requested

            should_save_latest = scheduled_save or stop_now
            should_save_archive = (
                (args.save_interval > 0 and next_step % args.save_interval == 0)
                or next_step == args.max_steps
            )
            if should_save_latest:
                if is_master:
                    _save_checkpoint(
                        args.run_dir / "latest.pt",
                        step=next_step,
                        raw_model=raw_model,
                        optimizer=optimizer,
                        args_dict=args_serializable,
                    )
                    if should_save_archive:
                        _save_checkpoint(
                            args.run_dir / f"step_{next_step:07d}.pt",
                            step=next_step,
                            raw_model=raw_model,
                            optimizer=optimizer,
                            args_dict=args_serializable,
                        )
                if world_size > 1:
                    dist.barrier()
                did_eval_or_save = True
                if stop_now:
                    break

            if did_eval_or_save:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_log = time.perf_counter()

    if wb_run is not None:
        wb_run.finish()
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
