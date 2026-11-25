"""Muon + AdamW hybrid optimizer (supporting 2D matrices & 3D stacked experts) and WSD schedule."""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch
import torch.distributed as dist


def _newton_schulz_core(X_wide: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step quintic Newton-Schulz core on canonical wide (rows <= cols) tensors."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = X_wide / (X_wide.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X


_NS_COMPILED = None


def newton_schulz_orthogonalize(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization over 2D or batched 3D matrices."""
    global _NS_COMPILED
    if G.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D tensor for Newton-Schulz, got shape {tuple(G.shape)}")
    orig_dtype = G.dtype
    work_dtype = torch.bfloat16 if G.is_cuda else torch.float32
    X = G.to(work_dtype)
    transposed = X.shape[-2] > X.shape[-1]
    if transposed:
        X = X.mT

    if G.is_cuda:
        if _NS_COMPILED is None:
            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)
            _NS_COMPILED = torch.compile(_newton_schulz_core)
        X = _NS_COMPILED(X, steps=steps)
    else:
        X = _newton_schulz_core(X, steps=steps)

    if transposed:
        X = X.mT
    return X.to(orig_dtype)


def _is_muon_param(name: str, param: torch.Tensor) -> bool:
    if param.ndim not in (2, 3):
        return False
    excluded = ("tok_emb", "lm_head", "router")
    return not any(tok in name for tok in excluded)


class MuonAdamW(torch.optim.Optimizer):
    """Single optimizer combining Moonlight-scaled Muon (2D + 3D experts) with decoupled AdamW."""

    def __init__(
        self,
        params: Iterable[dict],
        *,
        lr: float = 3e-4,
        muon_lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.95),
        muon_momentum: float = 0.95,
        weight_decay: float = 0.1,
        eps: float = 1e-8,
        ns_steps: int = 5,
    ) -> None:
        defaults = {
            "lr": lr,
            "muon_lr": muon_lr,
            "betas": betas,
            "muon_momentum": muon_momentum,
            "weight_decay": weight_decay,
            "eps": eps,
            "ns_steps": ns_steps,
            "use_muon": False,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):  # type: ignore[override]
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            use_muon = bool(group.get("use_muon", False))
            wd = float(group["weight_decay"])
            if use_muon:
                self._step_muon_group(group, wd=wd)
            else:
                self._step_adam_group(group, wd=wd)

        return loss

    def _step_muon_group(self, group: dict, *, wd: float) -> None:
        lr = float(group["muon_lr"])
        mom = float(group["muon_momentum"])
        ns_steps = int(group["ns_steps"])

        params_grad = [p for p in group["params"] if p.grad is not None]
        if not params_grad:
            return

        grads = [p.grad for p in params_grad]
        bufs: list[torch.Tensor] = []
        for p in params_grad:
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(p)
            bufs.append(state["momentum_buffer"])

        # Keep all momentum buffers updated on every rank so rank-0 checkpoints stay exact.
        if params_grad[0].device.type != "mps":
            torch._foreach_lerp_(bufs, grads, 1.0 - mom)
        else:
            for buf, g in zip(bufs, grads):
                buf.lerp_(g, 1.0 - mom)

        use_ddp_shard = (
            dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size() > 1
            and all(p.is_cuda and p.dtype == torch.float32 and p.is_contiguous() for p in params_grad)
        )

        if not use_ddp_shard:
            for p, g, buf in zip(params_grad, grads, bufs):
                update = g.lerp(buf, mom)
                ortho = newton_schulz_orthogonalize(update, steps=ns_steps)
                rms_scale = 0.2 * math.sqrt(max(p.shape[-2], p.shape[-1]))
                if wd > 0:
                    p.mul_(1.0 - lr * wd)
                p.add_(ortho.to(p.dtype), alpha=-lr * rms_scale)
            return

        world_size = dist.get_world_size()
        rank = dist.get_rank()
        order = sorted(range(len(params_grad)), key=lambda i: params_grad[i].numel(), reverse=True)
        buckets: list[list[int]] = [[] for _ in range(world_size)]
        bucket_numels = [0] * world_size
        for idx in order:
            target_r = min(range(world_size), key=lambda r: bucket_numels[r])
            buckets[target_r].append(idx)
            bucket_numels[target_r] += params_grad[idx].numel()

        for idx in buckets[rank]:
            p = params_grad[idx]
            g = grads[idx]
            buf = bufs[idx]
            update = g.lerp(buf, mom)
            ortho = newton_schulz_orthogonalize(update, steps=ns_steps)
            rms_scale = 0.2 * math.sqrt(max(p.shape[-2], p.shape[-1]))
            if wd > 0:
                p.mul_(1.0 - lr * wd)
            p.add_(ortho.to(p.dtype), alpha=-lr * rms_scale)

        max_shard = max(bucket_numels)
        if max_shard <= 0:
            return
        dev = params_grad[0].device
        send_buf = torch.empty(max_shard, dtype=torch.float32, device=dev)
        off = 0
        for idx in buckets[rank]:
            p = params_grad[idx]
            n = p.numel()
            send_buf[off : off + n].copy_(p.view(-1))
            off += n
        recv_buf = torch.empty(world_size * max_shard, dtype=torch.float32, device=dev)
        dist.all_gather_into_tensor(recv_buf, send_buf)
        for r in range(world_size):
            if r == rank:
                continue
            r_buf = recv_buf[r * max_shard : (r + 1) * max_shard]
            off = 0
            for idx in buckets[r]:
                p = params_grad[idx]
                n = p.numel()
                p.view(-1).copy_(r_buf[off : off + n])
                off += n

    def _step_adam_group(self, group: dict, *, wd: float) -> None:
        lr = float(group["lr"])
        beta1, beta2 = group["betas"]
        eps = float(group["eps"])

        params_grad = [p for p in group["params"] if p.grad is not None]
        if not params_grad:
            return

        can_batch = all(
            p.dtype == torch.float32 and p.grad.dtype == torch.float32 and p.is_contiguous() and p.grad.is_contiguous()
            for p in params_grad
        )
        if not can_batch:
            for p in params_grad:
                g = p.grad.float()
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                    state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
                step_val = int(state["step"].item()) + 1 if isinstance(state["step"], torch.Tensor) else int(state["step"]) + 1
                state["step"] = step_val
                exp_avg = state["exp_avg"]
                exp_avg_sq = state["exp_avg_sq"]
                exp_avg.lerp_(g, 1.0 - beta1)
                exp_avg_sq.lerp_(g * g, 1.0 - beta2)
                bc1 = 1.0 - beta1**step_val
                bc2 = 1.0 - beta2**step_val
                denom = (exp_avg_sq / bc2).sqrt().add_(eps)
                step_dir = (exp_avg / bc1) / denom
                if wd > 0:
                    p.mul_(1.0 - lr * wd)
                p.add_(step_dir.to(p.dtype), alpha=-lr)
            return

        use_fused = all(p.is_cuda for p in params_grad)
        step_device = params_grad[0].device if use_fused else torch.device("cpu")
        grads: list[torch.Tensor] = []
        exp_avgs: list[torch.Tensor] = []
        exp_avg_sqs: list[torch.Tensor] = []
        state_steps: list[torch.Tensor] = []

        for p in params_grad:
            state = self.state[p]
            if len(state) == 0:
                state["step"] = torch.zeros((), dtype=torch.float32, device=step_device)
                state["exp_avg"] = torch.zeros_like(p, dtype=torch.float32)
                state["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.float32)
            else:
                s = state["step"]
                if not isinstance(s, torch.Tensor):
                    state["step"] = torch.tensor(float(s), dtype=torch.float32, device=step_device)
                elif s.device != step_device or s.dtype != torch.float32:
                    state["step"] = s.to(device=step_device, dtype=torch.float32)
            grads.append(p.grad)
            exp_avgs.append(state["exp_avg"])
            exp_avg_sqs.append(state["exp_avg_sq"])
            state_steps.append(state["step"])

        torch.optim._functional.adamw(
            params_grad,
            grads,
            exp_avgs,
            exp_avg_sqs,
            [],
            state_steps,
            foreach=not use_fused,
            fused=use_fused,
            amsgrad=False,
            beta1=float(beta1),
            beta2=float(beta2),
            lr=lr,
            weight_decay=wd,
            eps=eps,
            maximize=False,
        )


def build_optimizer(
    model: torch.nn.Module,
    *,
    lr: float = 3e-4,
    muon_lr: float = 1e-3,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    optimizer_type: str = "muon_adamw",
) -> MuonAdamW:
    muon_params: list[torch.nn.Parameter] = []
    adam_decay_params: list[torch.nn.Parameter] = []
    adam_nodecay_params: list[torch.nn.Parameter] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if optimizer_type == "muon_adamw" and _is_muon_param(name, p):
            muon_params.append(p)
        elif p.ndim >= 2:
            adam_decay_params.append(p)
        else:
            adam_nodecay_params.append(p)

    groups: list[dict] = []
    if muon_params:
        groups.append(
            {
                "params": muon_params,
                "use_muon": True,
                "muon_lr": muon_lr,
                "base_muon_lr": muon_lr,
                "weight_decay": weight_decay,
            }
        )
    if adam_decay_params:
        groups.append(
            {
                "params": adam_decay_params,
                "use_muon": False,
                "lr": lr,
                "base_lr": lr,
                "weight_decay": weight_decay,
                "betas": betas,
            }
        )
    if adam_nodecay_params:
        groups.append(
            {
                "params": adam_nodecay_params,
                "use_muon": False,
                "lr": lr,
                "base_lr": lr,
                "weight_decay": 0.0,
                "betas": betas,
            }
        )
    return MuonAdamW(groups, lr=lr, muon_lr=muon_lr, betas=betas, weight_decay=weight_decay)


def wsd_lr_multiplier(
    step: int,
    *,
    warmup_steps: int,
    stable_steps: int,
    decay_steps: int,
    min_lr_ratio: float = 0.0,
    decay_type: str = "1_minus_sqrt",
) -> float:
    """Warmup-Stable-Decay multiplier in [min_lr_ratio, 1.0]."""
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    stable_end = warmup_steps + stable_steps
    if step < stable_end or decay_steps <= 0:
        return 1.0
    progress = min(1.0, float(step - stable_end) / float(decay_steps))
    if decay_type == "1_minus_sqrt":
        raw = 1.0 - math.sqrt(progress)
    elif decay_type == "cosine":
        raw = 0.5 * (1.0 + math.cos(math.pi * progress))
    else:
        raw = 1.0 - progress
    return min_lr_ratio + (1.0 - min_lr_ratio) * raw
