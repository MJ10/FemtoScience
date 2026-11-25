"""Modern Nov-2026 FemtoScience MoE: GQA + QK-Norm + Gated Attention (G1) + DeepSeek-V3 MoE + MTP."""

from __future__ import annotations

import contextlib
import math
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn


@dataclass
class ModelConfig:
    vocab_size: int = 65536
    d_model: int = 1024
    n_layers: int = 16
    n_heads: int = 16
    n_kv_heads: int = 4
    n_experts: int = 64
    top_k: int = 6
    d_ff_dense: int = 2560
    d_ff_shared: int = 512
    d_ff_expert: int = 256
    seq_len: int = 4096
    rope_theta: float = 1_000_000.0
    use_mtp: bool = True
    mtp_loss_weight: float = 0.3
    attn_gate: str = "elementwise"  # "elementwise", "headwise", "none"
    qk_norm: bool = True
    seq_aux_alpha: float = 1e-4
    moe_bias_lr: float = 1e-3
    tie_word_embeddings: bool = False
    use_grouped_mm: bool = True
    norm_eps: float = 1e-6

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @classmethod
    def from_toml(cls, path: str | Path, preset: str, **overrides: Any) -> ModelConfig:
        data = tomllib.loads(Path(path).read_text())
        if preset not in data:
            raise KeyError(f"Preset {preset!r} not in {path}. Available: {list(data.keys())}")
        merged = dict(data[preset])
        merged.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**merged)

    def param_counts(self) -> dict[str, int]:
        d = self.d_model
        kv_d = self.n_kv_heads * self.head_dim
        emb = self.vocab_size * d
        lm_head = 0 if self.tie_word_embeddings else self.vocab_size * d

        gate_p = 0
        if self.attn_gate == "elementwise":
            gate_p = d * d + d
        elif self.attn_gate == "headwise":
            gate_p = d * self.n_heads + self.n_heads
        qk_p = (2 * self.head_dim) if self.qk_norm else 0
        attn_block = (d * d + 2 * d * kv_d + d * d + gate_p + qk_p) + (2 * d)

        dense_ffn = 3 * d * self.d_ff_dense
        n_moe = max(0, self.n_layers - 1)
        shared_p = 3 * d * self.d_ff_shared
        router_p = d * self.n_experts
        routed_p = self.n_experts * 3 * d * self.d_ff_expert
        active_routed_p = self.top_k * 3 * d * self.d_ff_expert

        mtp_p = 0
        if self.use_mtp:
            mtp_p = (2 * d) + (2 * d * d) + attn_block + dense_ffn + d

        total_no_mtp = (
            emb
            + lm_head
            + d
            + self.n_layers * attn_block
            + dense_ffn
            + n_moe * (shared_p + router_p + routed_p)
        )
        total = total_no_mtp + mtp_p
        active_non_emb = (
            d
            + self.n_layers * attn_block
            + dense_ffn
            + n_moe * (shared_p + router_p + active_routed_p)
        )
        active_compute = active_non_emb + lm_head
        return {
            "total": total,
            "total_no_mtp": total_no_mtp,
            "active_compute": active_compute,
            "active_non_emb": active_non_emb,
            "embedding": emb,
            "lm_head": lm_head,
            "attention": self.n_layers * attn_block,
            "shared_experts": n_moe * shared_p + dense_ffn,
            "routed_experts": n_moe * routed_p,
            "mtp": mtp_p,
        }


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        if hasattr(F, "rms_norm"):
            return F.rms_norm(
                x.float(), (self.weight.shape[0],), self.weight.float(), self.eps
            ).to(orig_dtype)
        x_f = x.float()
        out = x_f * torch.rsqrt(x_f.pow(2).mean(-1, keepdim=True) + self.eps)
        return (out * self.weight.float()).to(orig_dtype)


def precompute_rope(head_dim: int, max_seq_len: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # q: (B, H, T, D), k: (B, H_kv, T, D), cos/sin: (max_len, D//2)
    c = cos[position_ids].unsqueeze(1).to(q.dtype)
    s = sin[position_ids].unsqueeze(1).to(q.dtype)

    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)

    return _rot(q), _rot(k)


@dataclass
class LayerKVCache:
    """Preallocated single-layer KV cache with static-shape index writes."""

    k: torch.Tensor
    v: torch.Tensor

    def update(
        self, k_new: torch.Tensor, v_new: torch.Tensor, cache_pos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.k.index_copy_(2, cache_pos, k_new.to(self.k.dtype))
        self.v.index_copy_(2, cache_pos, v_new.to(self.v.dtype))
        return self.k, self.v


@dataclass
class StaticKVCache:
    """Static KV cache across all trunk layers and the optional MTP-1 block."""

    trunk: list[LayerKVCache]
    mtp: LayerKVCache | None = None
    trunk_len: int = 0
    mtp_len: int = 0

    @classmethod
    def allocate(
        cls,
        cfg: ModelConfig,
        *,
        batch_size: int,
        max_seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> StaticKVCache:
        shape = (batch_size, cfg.n_kv_heads, max_seq_len, cfg.head_dim)
        trunk = [
            LayerKVCache(
                k=torch.zeros(shape, device=device, dtype=dtype),
                v=torch.zeros(shape, device=device, dtype=dtype),
            )
            for _ in range(cfg.n_layers)
        ]
        mtp = (
            LayerKVCache(
                k=torch.zeros(shape, device=device, dtype=dtype),
                v=torch.zeros(shape, device=device, dtype=dtype),
            )
            if cfg.use_mtp
            else None
        )
        return cls(trunk=trunk, mtp=mtp)

    def reset(self) -> None:
        for layer in self.trunk:
            layer.k.zero_()
            layer.v.zero_()
        if self.mtp is not None:
            self.mtp.k.zero_()
            self.mtp.v.zero_()
        self.trunk_len = 0
        self.mtp_len = 0


_COMPILED_FLEX_ATTENTION: Any = None


def _get_compiled_flex_attention() -> Any:
    global _COMPILED_FLEX_ATTENTION
    if _COMPILED_FLEX_ATTENTION is None:
        from torch.nn.attention.flex_attention import flex_attention

        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)
        _COMPILED_FLEX_ATTENTION = torch.compile(flex_attention, dynamic=True)
    return _COMPILED_FLEX_ATTENTION


@torch.compiler.disable
def _build_doc_mask(doc_ids: torch.Tensor) -> tuple[Any, torch.Tensor | None]:
    bsz, seqlen = doc_ids.shape
    if doc_ids.is_cuda:
        from torch.nn.attention.flex_attention import create_block_mask

        def _doc_causal(
            b: torch.Tensor, _h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
        ) -> torch.Tensor:
            return (q_idx >= kv_idx) & (doc_ids[b, q_idx] == doc_ids[b, kv_idx])

        block_mask = create_block_mask(
            _doc_causal, B=bsz, H=None, Q_LEN=seqlen, KV_LEN=seqlen, device=doc_ids.device
        )
        return block_mask, None

    q_idx = torch.arange(seqlen, device=doc_ids.device)[:, None]
    kv_idx = torch.arange(seqlen, device=doc_ids.device)[None, :]
    causal = q_idx >= kv_idx
    same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]
    return None, (causal.unsqueeze(0) & same_doc).unsqueeze(1)


class GatedGQA(nn.Module):
    """GQA + QK-Norm + Qwen3 NeurIPS-2025 G1 post-SDPA sigmoid attention gate."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        d = cfg.d_model
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        self.attn_gate = cfg.attn_gate

        self.q_proj = nn.Linear(d, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, d, bias=False)

        self.q_norm = RMSNorm(self.head_dim, cfg.norm_eps) if cfg.qk_norm else None
        self.k_norm = RMSNorm(self.head_dim, cfg.norm_eps) if cfg.qk_norm else None

        if self.attn_gate == "elementwise":
            self.gate_proj = nn.Linear(d, self.n_heads * self.head_dim, bias=True)
        elif self.attn_gate == "headwise":
            self.gate_proj = nn.Linear(d, self.n_heads, bias=True)
        elif self.attn_gate == "none":
            self.gate_proj = None
        else:
            raise ValueError(f"Unsupported attn_gate: {self.attn_gate}")

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        block_mask: Any = None,
        attn_mask: torch.Tensor | None = None,
        kv_cache: LayerKVCache | None = None,
        cache_pos: torch.Tensor | None = None,
        kv_len: int | None = None,
    ) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        q = self.q_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim)
        k = self.k_proj(x).view(bsz, seqlen, self.n_kv_heads, self.head_dim)
        v = self.v_proj(x).view(bsz, seqlen, self.n_kv_heads, self.head_dim)

        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)

        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        q, k = apply_rope(q, k, cos, sin, position_ids)

        if kv_cache is not None:
            assert cache_pos is not None
            k_all, v_all = kv_cache.update(k, v, cache_pos)
            if kv_len is not None:
                k = k_all[:, :, :kv_len].to(q.dtype)
                v = v_all[:, :, :kv_len].to(q.dtype)
            else:
                k = k_all.to(q.dtype)
                v = v_all.to(q.dtype)
            if attn_mask is None:
                if seqlen == 1:
                    use_causal = False
                elif kv_len is not None and seqlen == kv_len:
                    use_causal = True
                else:
                    eff_len = k.shape[2]
                    k_pos = torch.arange(eff_len, device=q.device)[None, :]
                    attn_mask = (k_pos <= cache_pos[:, None]).view(1, 1, seqlen, eff_len)
                    use_causal = False
            else:
                use_causal = False
        else:
            use_causal = True

        if block_mask is not None:
            if q.is_cuda and not torch.compiler.is_compiling():
                flex_fn = _get_compiled_flex_attention()
            else:
                from torch.nn.attention.flex_attention import flex_attention as flex_fn

            out = flex_fn(q, k, v, block_mask=block_mask, enable_gqa=(self.n_rep > 1))
        elif attn_mask is not None:
            if self.n_rep > 1 and not q.is_cuda:
                k = k.repeat_interleave(self.n_rep, dim=1)
                v = v.repeat_interleave(self.n_rep, dim=1)
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
            else:
                out = F.scaled_dot_product_attention(
                    q, k, v, attn_mask=attn_mask, is_causal=False, enable_gqa=(self.n_rep > 1)
                )
        elif self.n_rep > 1 and not q.is_cuda:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
            out = F.scaled_dot_product_attention(q, k, v, is_causal=use_causal)
        else:
            out = F.scaled_dot_product_attention(
                q, k, v, is_causal=use_causal, enable_gqa=(self.n_rep > 1)
            )

        out = out.transpose(1, 2)
        if self.gate_proj is not None:
            gate = torch.sigmoid(self.gate_proj(x))
            if self.attn_gate == "elementwise":
                gate = gate.view(bsz, seqlen, self.n_heads, self.head_dim)
            else:
                gate = gate.view(bsz, seqlen, self.n_heads, 1)
            out = out * gate

        return self.o_proj(out.reshape(bsz, seqlen, self.n_heads * self.head_dim))


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class MoELayer(nn.Module):
    """DeepSeek-V3 fine-grained MoE with shared expert, sigmoid router, and aux-loss-free bias."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.n_experts = cfg.n_experts
        self.top_k = cfg.top_k
        self.seq_aux_alpha = cfg.seq_aux_alpha
        self.use_grouped_mm = cfg.use_grouped_mm

        self.shared_expert = SwiGLU(cfg.d_model, cfg.d_ff_shared)
        self.router = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)

        self.w1 = nn.Parameter(torch.empty(cfg.n_experts, cfg.d_ff_expert, cfg.d_model))
        self.w3 = nn.Parameter(torch.empty(cfg.n_experts, cfg.d_ff_expert, cfg.d_model))
        self.w2 = nn.Parameter(torch.empty(cfg.n_experts, cfg.d_model, cfg.d_ff_expert))

        self.register_buffer("e_bias", torch.zeros(cfg.n_experts, dtype=torch.float32))
        self.register_buffer(
            "expert_load_accum", torch.zeros(cfg.n_experts, dtype=torch.float32), persistent=False
        )
        self._rollout_w1: torch.Tensor | None = None
        self._rollout_w3: torch.Tensor | None = None
        self._rollout_w2: torch.Tensor | None = None
        self._rollout_w1_t: torch.Tensor | None = None
        self._rollout_w3_t: torch.Tensor | None = None
        self._rollout_w2_t: torch.Tensor | None = None
        self._record_routing: bool = False
        self._last_topk_idx: torch.Tensor | None = None

    def _apply(self, fn, recurse=True):  # type: ignore[override]
        # Keep the MoE routing bias in fp32 under model.to(bf16)/half(): it ranks near-tied
        # expert scores, and rounding it to bf16 flips routing decisions.
        bias = self._buffers.get("e_bias")
        out = super()._apply(fn, recurse)
        new = self._buffers.get("e_bias")
        if bias is not None and new is not None and new.dtype != torch.float32:
            self._buffers["e_bias"] = bias.to(device=new.device, dtype=torch.float32)
        return out

    @torch.no_grad()
    def prepare_rollout_cache(self, dtype: torch.dtype = torch.bfloat16) -> None:
        self._rollout_w1 = self.w1.detach().to(dtype).contiguous()
        self._rollout_w3 = self.w3.detach().to(dtype).contiguous()
        self._rollout_w2 = self.w2.detach().to(dtype).contiguous()
        self._rollout_w1_t = self._rollout_w1.transpose(-2, -1).contiguous()
        self._rollout_w3_t = self._rollout_w3.transpose(-2, -1).contiguous()
        self._rollout_w2_t = self._rollout_w2.transpose(-2, -1).contiguous()

    def clear_rollout_cache(self) -> None:
        self._rollout_w1 = None
        self._rollout_w3 = None
        self._rollout_w2 = None
        self._rollout_w1_t = None
        self._rollout_w3_t = None
        self._rollout_w2_t = None

    def _run_routed_experts(
        self, x_sorted: torch.Tensor, expert_counts: torch.Tensor
    ) -> torch.Tensor:
        use_bf16_autocast = (
            torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.bfloat16
        )
        if (
            self.use_grouped_mm
            and x_sorted.is_cuda
            and (x_sorted.dtype == torch.bfloat16 or use_bf16_autocast)
            and (hasattr(F, "grouped_mm") or hasattr(torch, "_grouped_mm"))
        ):
            gmm = F.grouped_mm if hasattr(F, "grouped_mm") else torch._grouped_mm
            offs = torch.cumsum(expert_counts, dim=0, dtype=torch.int32)
            x_in = x_sorted.to(torch.bfloat16)
            if not self.training and self._rollout_w1_t is not None:
                w1_t = self._rollout_w1_t
                w3_t = self._rollout_w3_t
                w2_t = self._rollout_w2_t
            else:
                w1_t = self.w1.transpose(-2, -1).to(torch.bfloat16)
                w3_t = self.w3.transpose(-2, -1).to(torch.bfloat16)
                w2_t = self.w2.transpose(-2, -1).to(torch.bfloat16)
            h = F.silu(gmm(x_in, w1_t, offs=offs))
            h = h * gmm(x_in, w3_t, offs=offs)
            return gmm(h, w2_t, offs=offs).to(x_sorted.dtype)

        y_sorted = torch.empty_like(x_sorted)
        counts = expert_counts.tolist()
        start = 0
        for e, c in enumerate(counts):
            if c == 0:
                continue
            end = start + c
            xe = x_sorted[start:end]
            h = F.silu(F.linear(xe, self.w1[e])) * F.linear(xe, self.w3[e])
            y_sorted[start:end] = F.linear(h, self.w2[e])
            start = end
        return y_sorted

    def forward(
        self,
        x: torch.Tensor,
        *,
        forced_topk_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seqlen, d = x.shape
        n_tok = bsz * seqlen
        x_flat = x.reshape(n_tok, d)

        logits = self.router(x_flat).float()
        scores = torch.sigmoid(logits)
        if forced_topk_idx is not None:
            topk_idx = forced_topk_idx.to(device=x.device, dtype=torch.long)
        else:
            biased = scores + self.e_bias
            _, topk_idx = torch.topk(biased, self.top_k, dim=-1)

        topk_w = scores.gather(dim=-1, index=topk_idx)
        topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)).to(x.dtype)
        if self._record_routing:
            self._last_topk_idx = topk_idx.detach()

        if not self.training and n_tok <= 8 and forced_topk_idx is None:
            # Small-batch decode fast path: indexed bmm reads only active expert slices (~54x less HBM at B=1).
            flat_exp = topk_idx.reshape(-1)
            if self._rollout_w1 is not None and x.is_cuda:
                w_dtype = self._rollout_w1.dtype
                x_cal = x_flat.to(w_dtype)
                w1_sel = self._rollout_w1[flat_exp]
                w3_sel = self._rollout_w3[flat_exp]
                w2_sel = self._rollout_w2[flat_exp]
            else:
                w_dtype = x.dtype
                x_cal = x_flat
                w1_sel = self.w1.to(w_dtype)[flat_exp]
                w3_sel = self.w3.to(w_dtype)[flat_exp]
                w2_sel = self.w2.to(w_dtype)[flat_exp]
            x_exp = x_cal.unsqueeze(1).expand(n_tok, self.top_k, d).reshape(-1, d, 1)
            h = F.silu(torch.bmm(w1_sel, x_exp)) * torch.bmm(w3_sel, x_exp)
            y = torch.bmm(w2_sel, h).squeeze(-1).view(n_tok, self.top_k, d).to(x.dtype)
            routed_out = (y * topk_w.unsqueeze(-1)).sum(dim=1).view(bsz, seqlen, d)
            return routed_out + self.shared_expert(x), x.new_zeros((), dtype=torch.float32)

        aux_loss = x.new_zeros((), dtype=torch.float32)
        flat_exp = topk_idx.reshape(-1)
        if self.training and self.seq_aux_alpha > 0:
            scores_seq = scores.view(bsz, seqlen, self.n_experts)
            norm_scores = scores_seq / (scores_seq.sum(dim=-1, keepdim=True) + 1e-20)
            p_i = norm_scores.mean(dim=1)
            seq_idx = topk_idx.view(bsz, seqlen * self.top_k)
            seq_counts = torch.zeros(bsz, self.n_experts, device=x.device, dtype=torch.int32)
            seq_counts.scatter_add_(1, seq_idx, torch.ones_like(seq_idx, dtype=torch.int32))
            f_i = (self.n_experts / (self.top_k * seqlen)) * seq_counts.float()
            aux_loss = self.seq_aux_alpha * (f_i * p_i).sum(dim=-1).mean()
            expert_counts = seq_counts.sum(dim=0, dtype=torch.int32)
        else:
            expert_counts = torch.zeros(self.n_experts, device=x.device, dtype=torch.int32)
            expert_counts.scatter_add_(0, flat_exp, torch.ones_like(flat_exp, dtype=torch.int32))

        if self.training:
            with torch.no_grad():
                self.expert_load_accum.add_(expert_counts.float())

        flat_w = topk_w.reshape(-1, 1)
        tok_idx = torch.arange(n_tok, device=x.device).unsqueeze(1).expand(n_tok, self.top_k).reshape(-1)

        order = torch.argsort(flat_exp.to(torch.int32))
        sorted_tok = tok_idx[order]
        sorted_w = flat_w[order]

        x_sorted = x_flat[sorted_tok]
        y_sorted = self._run_routed_experts(x_sorted, expert_counts) * sorted_w

        y_flat = torch.zeros_like(x_flat)
        y_flat.index_add_(0, sorted_tok, y_sorted.to(x_flat.dtype))

        out = y_flat.view(bsz, seqlen, d) + self.shared_expert(x)
        return out, aux_loss

    @torch.no_grad()
    def update_bias(self, bias_lr: float) -> dict[str, float]:
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(self.expert_load_accum, op=dist.ReduceOp.SUM)
        total = self.expert_load_accum.sum()
        if total <= 0:
            return {"max_vio": 0.0, "min_frac": 1.0, "max_frac": 1.0}
        avg = self.expert_load_accum.mean()
        self.e_bias.add_(bias_lr * torch.sign(avg - self.expert_load_accum))
        max_vio = float(((self.expert_load_accum.max() - avg) / (avg + 1e-9)).item())
        min_frac = float((self.expert_load_accum.min() / (avg + 1e-9)).item())
        max_frac = float((self.expert_load_accum.max() / (avg + 1e-9)).item())
        self.expert_load_accum.zero_()
        return {"max_vio": max_vio, "min_frac": min_frac, "max_frac": max_frac}


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, *, is_moe: bool) -> None:
        super().__init__()
        self.norm_1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = GatedGQA(cfg)
        self.norm_2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.is_moe = is_moe
        self.ffn: nn.Module = MoELayer(cfg) if is_moe else SwiGLU(cfg.d_model, cfg.d_ff_dense)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        block_mask: Any = None,
        attn_mask: torch.Tensor | None = None,
        kv_cache: LayerKVCache | None = None,
        cache_pos: torch.Tensor | None = None,
        kv_len: int | None = None,
        forced_topk_idx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = x + self.attn(
            self.norm_1(x),
            cos,
            sin,
            position_ids,
            block_mask=block_mask,
            attn_mask=attn_mask,
            kv_cache=kv_cache,
            cache_pos=cache_pos,
            kv_len=kv_len,
        )
        if self.is_moe:
            ff_out, aux_loss = self.ffn(self.norm_2(x), forced_topk_idx=forced_topk_idx)
            return x + ff_out, aux_loss
        return x + self.ffn(self.norm_2(x)), x.new_zeros((), dtype=torch.float32)


def _chunk_ce_loss_and_dlogits_eager(
    logits_c: torch.Tensor,
    safe_t: torch.Tensor,
    mc_f: torch.Tensor,
    valid_count: torch.Tensor,
    compute_dtype: torch.dtype,
    need_grad: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if logits_c.is_cuda:
        logits_f = logits_c.float()
        lse = torch.logsumexp(logits_f, dim=-1)
        t_logit = logits_f.gather(1, safe_t.unsqueeze(1)).squeeze(1)
        loss_c = ((lse - t_logit) * mc_f).sum()
        if not need_grad:
            return loss_c, None
        col_idx = torch.arange(logits_c.shape[1], device=logits_c.device).unsqueeze(0)
        is_target = col_idx == safe_t.unsqueeze(1)
        probs = torch.exp(logits_f - lse.unsqueeze(1))
        scale = (mc_f / valid_count).unsqueeze(1)
        dlogits_c = (torch.where(is_target, probs - 1.0, probs) * scale).to(compute_dtype)
        return loss_c, dlogits_c

    logits_f = logits_c.float()
    lse = torch.logsumexp(logits_f, dim=-1)
    t_logit = logits_f.gather(1, safe_t.unsqueeze(1)).squeeze(1)
    loss_c = ((lse - t_logit) * mc_f).sum()
    if not need_grad:
        return loss_c, None
    logits_f.sub_(lse.unsqueeze(1)).exp_()
    logits_f.scatter_add_(1, safe_t.unsqueeze(1), -mc_f.unsqueeze(1))
    logits_f.mul_((mc_f / valid_count).unsqueeze(1))
    dlogits_c = logits_f.to(compute_dtype)
    return loss_c, dlogits_c


_CHUNK_CE_CUDA = None


def _get_chunk_ce_fn(is_cuda: bool):
    global _CHUNK_CE_CUDA
    if not is_cuda:
        return _chunk_ce_loss_and_dlogits_eager
    if _CHUNK_CE_CUDA is None:
        _CHUNK_CE_CUDA = torch.compile(_chunk_ce_loss_and_dlogits_eager, dynamic=True)
    return _CHUNK_CE_CUDA


class _ChunkedLinearCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        targets: torch.Tensor,
        ignore_index: int,
        chunk_size: int,
    ) -> torch.Tensor:
        bf16_autocast = (
            x.is_cuda
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.bfloat16
        )
        compute_dtype = torch.bfloat16 if bf16_autocast else x.dtype
        amp_off = torch.amp.autocast(device_type="cuda", enabled=False) if x.is_cuda else contextlib.nullcontext()
        has_dx = bool(ctx.needs_input_grad[0])
        has_dw = bool(ctx.needs_input_grad[1])
        need_grad = has_dx or has_dw
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype

        with amp_off:
            n_tok, d = x.shape
            x_in = x.detach().to(compute_dtype)
            w_in = weight.detach().to(compute_dtype)
            valid_mask = targets != ignore_index
            valid_count = valid_mask.sum().to(torch.float32).clamp_min(1.0)
            loss_sum = torch.zeros((), device=x.device, dtype=torch.float32)

            dx = torch.empty((n_tok, d), device=x.device, dtype=compute_dtype) if has_dx else None
            dw = torch.zeros(weight.shape, device=x.device, dtype=torch.float32) if has_dw else None
            chunk_fn = _get_chunk_ce_fn(x.is_cuda)

            for start in range(0, n_tok, chunk_size):
                end = min(start + chunk_size, n_tok)
                xc = x_in[start:end]
                tc = targets[start:end]
                mc = valid_mask[start:end]
                safe_t = torch.where(mc, tc, 0)
                mc_f = mc.to(torch.float32)

                logits_c = F.linear(xc, w_in)
                loss_c, dlogits_c = chunk_fn(logits_c, safe_t, mc_f, valid_count, compute_dtype, need_grad)
                loss_sum = loss_sum + loss_c

                if dlogits_c is not None:
                    if dx is not None:
                        dx[start:end] = torch.matmul(dlogits_c, w_in)
                    if dw is not None:
                        dw.add_(torch.matmul(dlogits_c.T, xc))

            ctx.save_for_backward(dx, dw)
            return loss_sum / valid_count

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):  # type: ignore[override]
        dx, dw = ctx.saved_tensors
        grad_x = (dx * grad_out.to(dx.dtype)).to(ctx.x_dtype) if dx is not None else None
        grad_w = (dw * grad_out.to(dw.dtype)).to(ctx.w_dtype) if dw is not None else None
        return grad_x, grad_w, None, None, None


@torch.compiler.disable
def chunked_linear_cross_entropy(
    x: torch.Tensor,
    weight: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = -100,
    chunk_size: int = 4096,
) -> torch.Tensor:
    """Memory-efficient exact F.linear + cross_entropy over token chunks without giant logits."""
    return _ChunkedLinearCrossEntropy.apply(
        x.reshape(-1, x.shape[-1]),
        weight,
        targets.reshape(-1),
        ignore_index,
        chunk_size,
    )


class MTPHead(nn.Module):
    """Depth-1 Multi-Token Prediction module (DeepSeek-V3 style)."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.norm_h = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.norm_emb = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.proj = nn.Linear(2 * cfg.d_model, cfg.d_model, bias=False)
        self.block = TransformerBlock(cfg, is_moe=False)
        self.norm_out = RMSNorm(cfg.d_model, cfg.norm_eps)

    def forward_hidden(
        self,
        h: torch.Tensor,
        next_emb: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        block_mask: Any = None,
        attn_mask: torch.Tensor | None = None,
        kv_cache: LayerKVCache | None = None,
        cache_pos: torch.Tensor | None = None,
        kv_len: int | None = None,
    ) -> torch.Tensor:
        z = self.proj(torch.cat([self.norm_h(h), self.norm_emb(next_emb)], dim=-1))
        z, _ = self.block(
            z,
            cos,
            sin,
            position_ids,
            block_mask=block_mask,
            attn_mask=attn_mask,
            kv_cache=kv_cache,
            cache_pos=cache_pos,
            kv_len=kv_len,
        )
        return self.norm_out(z)

    def forward(
        self,
        h: torch.Tensor,
        next_emb: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor,
        lm_head: nn.Linear,
    ) -> torch.Tensor:
        return lm_head(self.forward_hidden(h, next_emb, cos, sin, position_ids))


class FemtoScienceMoE(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(cfg, is_moe=(i > 0)) for i in range(cfg.n_layers)]
        )
        self.norm_f = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        self.mtp = MTPHead(cfg) if cfg.use_mtp else None

        cos, sin = precompute_rope(cfg.head_dim, cfg.seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        res_scale = 1.0 / math.sqrt(2.0 * self.cfg.n_layers)
        for name, p in self.named_parameters():
            if p.ndim < 2:
                if "gate_proj.bias" in name:
                    nn.init.zeros_(p)
                continue
            std = 0.02
            if any(k in name for k in ("o_proj.weight", "ffn.w2", "shared_expert.w2")):
                std = 0.02 * res_scale
            nn.init.normal_(p, mean=0.0, std=std)

    def _ensure_rope(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len > self.rope_cos.shape[0]:
            cos, sin = precompute_rope(self.cfg.head_dim, seq_len, self.cfg.rope_theta)
            self.rope_cos = cos.to(device)
            self.rope_sin = sin.to(device)
        return self.rope_cos, self.rope_sin

    @torch.no_grad()
    def prepare_rollout_cache(self, dtype: torch.dtype = torch.bfloat16) -> None:
        for blk in self.blocks:
            if blk.is_moe:
                blk.ffn.prepare_rollout_cache(dtype=dtype)

    def clear_rollout_cache(self) -> None:
        for blk in self.blocks:
            if blk.is_moe:
                blk.ffn.clear_rollout_cache()

    def forward_norm_hidden(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        *,
        replay_routing: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Run transformer trunk + final RMSNorm without projecting all tokens through lm_head."""
        bsz, seqlen = input_ids.shape
        if position_ids is None:
            position_ids = (
                torch.arange(seqlen, device=input_ids.device, dtype=torch.long)
                .unsqueeze(0)
                .expand(bsz, seqlen)
            )
        cos, sin = self._ensure_rope(max(seqlen, self.cfg.seq_len), input_ids.device)
        block_mask = None
        attn_mask = None
        if doc_ids is not None:
            block_mask, attn_mask = _build_doc_mask(doc_ids)

        h = self.tok_emb(input_ids)
        moe_i = 0
        for blk in self.blocks:
            forced = None
            if blk.is_moe and replay_routing is not None:
                forced = replay_routing[moe_i]
                moe_i += 1
            h, _ = blk(
                h,
                cos,
                sin,
                position_ids,
                block_mask=block_mask,
                attn_mask=attn_mask,
                forced_topk_idx=forced,
            )
        return self.norm_f(h)

    @torch.no_grad()
    def forward_norm_hidden_with_routing(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Run forward_norm_hidden while capturing uint8 MoE expert indices for R3 replay."""
        moe_layers = [blk.ffn for blk in self.blocks if blk.is_moe]
        for m in moe_layers:
            m._record_routing = True
        try:
            h_norm = self.forward_norm_hidden(input_ids, position_ids=position_ids, doc_ids=doc_ids)
            routing = [m._last_topk_idx.to(torch.uint8) for m in moe_layers if m._last_topk_idx is not None]
        finally:
            for m in moe_layers:
                m._record_routing = False
                m._last_topk_idx = None
        return h_norm, routing

    def forward_trunk(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor | None = None,
        *,
        kv_cache: StaticKVCache | None = None,
        cache_pos: torch.Tensor | None = None,
        kv_len: int | None = None,
        attn_mask: torch.Tensor | None = None,
        last_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seqlen = input_ids.shape
        if position_ids is None:
            position_ids = (
                torch.arange(seqlen, device=input_ids.device, dtype=torch.long)
                .unsqueeze(0)
                .expand(bsz, seqlen)
            )
        cos, sin = self._ensure_rope(max(seqlen, self.cfg.seq_len), input_ids.device)

        h = self.tok_emb(input_ids)
        for idx, blk in enumerate(self.blocks):
            layer_cache = kv_cache.trunk[idx] if kv_cache is not None else None
            h, _ = blk(
                h,
                cos,
                sin,
                position_ids,
                attn_mask=attn_mask,
                kv_cache=layer_cache,
                cache_pos=cache_pos,
                kv_len=kv_len,
            )

        h_head = self.norm_f(h[:, -1:, :] if last_only else h)
        logits = self.lm_head(h_head)
        return h, logits

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        eos_id: int | None = None,
        doc_ids: torch.Tensor | None = None,
        block_mask: Any = None,
        attn_mask: torch.Tensor | None = None,
        mtp_block_mask: Any = None,
        mtp_attn_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz, seqlen = input_ids.shape
        if position_ids is None:
            position_ids = torch.arange(seqlen, device=input_ids.device, dtype=torch.long).unsqueeze(0).expand(bsz, seqlen)
        cos, sin = self._ensure_rope(max(seqlen, self.cfg.seq_len), input_ids.device)

        if doc_ids is not None and block_mask is None and attn_mask is None:
            block_mask, attn_mask = _build_doc_mask(doc_ids)

        h = self.tok_emb(input_ids)
        total_aux = h.new_zeros((), dtype=torch.float32)
        for blk in self.blocks:
            h, aux = blk(h, cos, sin, position_ids, block_mask=block_mask, attn_mask=attn_mask)
            total_aux = total_aux + aux

        h_norm = self.norm_f(h)
        if targets is None:
            return {"logits": self.lm_head(h_norm)}

        ce_loss = chunked_linear_cross_entropy(h_norm, self.lm_head.weight, targets, ignore_index=-100)
        mtp_loss = h.new_zeros((), dtype=torch.float32)
        if self.mtp is not None and seqlen > 1:
            if doc_ids is not None and mtp_block_mask is None and mtp_attn_mask is None:
                mtp_block_mask, mtp_attn_mask = _build_doc_mask(doc_ids[:, :-1])
            next_emb = self.tok_emb(input_ids[:, 1:])
            mtp_h = self.mtp.forward_hidden(
                h[:, :-1, :],
                next_emb,
                cos,
                sin,
                position_ids[:, 1:],
                block_mask=mtp_block_mask,
                attn_mask=mtp_attn_mask,
            )
            mtp_targets = targets[:, 1:]
            if eos_id is not None:
                mtp_targets = torch.where(
                    (targets[:, :-1] == eos_id)
                    | (input_ids[:, :-1] == eos_id)
                    | (input_ids[:, 1:] == eos_id),
                    -100,
                    mtp_targets,
                )
            mtp_targets = torch.where(targets[:, :-1] == -100, -100, mtp_targets)
            mtp_loss = chunked_linear_cross_entropy(
                mtp_h, self.lm_head.weight, mtp_targets, ignore_index=-100
            )

        loss = ce_loss.float() + self.cfg.mtp_loss_weight * mtp_loss.float() + total_aux
        return {
            "loss": loss,
            "ce_loss": ce_loss.detach().float(),
            "mtp_loss": mtp_loss.detach().float(),
            "aux_loss": total_aux.detach().float(),
        }

    @torch.no_grad()
    def update_moe_biases(self, return_stats: bool = True) -> dict[str, float]:
        moe_layers = [blk.ffn for blk in self.blocks if blk.is_moe]
        if not moe_layers:
            return (
                {"moe_max_vio": 0.0, "moe_min_frac": 1.0, "moe_max_frac": 1.0, "moe_bias_abs": 0.0}
                if return_stats
                else {}
            )

        stacked = torch.stack([m.expert_load_accum for m in moe_layers], dim=0)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(stacked, op=dist.ReduceOp.SUM)

        totals = stacked.sum(dim=-1, keepdim=True)
        active = totals > 0
        avg = stacked.mean(dim=-1, keepdim=True)
        deltas = torch.where(active, self.cfg.moe_bias_lr * torch.sign(avg - stacked), 0.0)
        for i, m in enumerate(moe_layers):
            m.e_bias.add_(deltas[i])
            m.expert_load_accum.zero_()

        if not return_stats:
            return {}

        avg_1d = avg.squeeze(-1)
        denom = avg_1d + 1e-9
        active_1d = active.squeeze(-1)
        layer_max = stacked.max(dim=-1).values
        layer_min = stacked.min(dim=-1).values
        max_vios = torch.where(active_1d, (layer_max - avg_1d) / denom, 0.0)
        min_fracs = torch.where(active_1d, layer_min / denom, 1.0)
        max_fracs = torch.where(active_1d, layer_max / denom, 1.0)
        bias_abs = torch.stack([m.e_bias.abs().mean() for m in moe_layers]).mean()
        vals = torch.stack([max_vios.max(), min_fracs.min(), max_fracs.max(), bias_abs]).tolist()
        return {
            "moe_max_vio": vals[0],
            "moe_min_frac": vals[1],
            "moe_max_frac": vals[2],
            "moe_bias_abs": vals[3],
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        eos_id: int | None = None,
    ) -> torch.Tensor:
        self.eval()
        ids = input_ids
        for _ in range(max_new_tokens):
            ctx = ids[:, -self.cfg.seq_len :]
            logits = self.forward(ctx)["logits"][:, -1, :]
            if temperature <= 0:
                next_tok = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                probs = F.softmax(logits.float() / temperature, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1)
            ids = torch.cat([ids, next_tok], dim=-1)
            if eos_id is not None and (next_tok == eos_id).all():
                break
        return ids
