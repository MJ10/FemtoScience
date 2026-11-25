"""Standalone HuggingFace auto_map exporter for FemtoScienceMoE and FemtoScienceTokenizer."""

from __future__ import annotations

import argparse
import dataclasses
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import torch

from femtoscience.eval import load_model_from_checkpoint
from femtoscience.tokenizer import (
    ATOMIC_MODALITY_ENTRIES,
    BOS_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    SPECIAL_TOKENS,
    FemtoScienceTokenizer,
)

_CONFIGURATION_PY = '''"""Standalone FemtoScienceMoE configuration for HuggingFace auto_map."""

from __future__ import annotations

try:
    from transformers import PretrainedConfig as _BaseConfig
except ImportError:  # pragma: no cover

    class _BaseConfig:  # type: ignore[no-redef]
        model_type = "femtoscience_moe"

        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)


class FemtoScienceConfig(_BaseConfig):
    """Configuration class for FemtoScienceMoEForCausalLM."""

    model_type = "femtoscience_moe"
    # Standard transformers names for the architecture fields, for generic tooling.
    attribute_map = {
        "hidden_size": "d_model",
        "num_hidden_layers": "n_layers",
        "num_attention_heads": "n_heads",
        "num_key_value_heads": "n_kv_heads",
        "num_local_experts": "n_experts",
        "max_position_embeddings": "seq_len",
    }

    def __init__(
        self,
        vocab_size: int = 65536,
        d_model: int = 1024,
        n_layers: int = 16,
        n_heads: int = 16,
        n_kv_heads: int = 4,
        n_experts: int = 64,
        num_experts_per_tok: int = 6,
        d_ff_dense: int = 2560,
        d_ff_shared: int = 512,
        d_ff_expert: int = 256,
        seq_len: int = 4096,
        rope_theta: float = 1_000_000.0,
        attn_gate: str = "elementwise",
        qk_norm: bool = True,
        tie_word_embeddings: bool = False,
        norm_eps: float = 1e-6,
        bos_token_id: int = 0,
        eos_token_id: int = 1,
        pad_token_id: int = 2,
        **kwargs,
    ) -> None:
        # Bundles exported before the rename store the router's experts-per-token as `top_k`, which
        # transformers reserves for sampling (generate() rejects a config that sets it). Read it as an alias.
        if "top_k" in kwargs:
            num_experts_per_tok = kwargs.pop("top_k")
        # Same for the training flag `use_mtp` (transformers would read it as "use MTP speculative decoding").
        if "use_mtp" in kwargs:
            kwargs.setdefault("mtp_head", kwargs.pop("use_mtp"))
        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        # Set architecture fields *after* the base init so base-class defaults cannot override them.
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.n_kv_heads = int(n_kv_heads)
        self.n_experts = int(n_experts)
        self.num_experts_per_tok = int(num_experts_per_tok)
        self.d_ff_dense = int(d_ff_dense)
        self.d_ff_shared = int(d_ff_shared)
        self.d_ff_expert = int(d_ff_expert)
        self.seq_len = int(seq_len)
        self.rope_theta = float(rope_theta)
        self.attn_gate = str(attn_gate)
        self.qk_norm = bool(qk_norm)
        self.tie_word_embeddings = bool(tie_word_embeddings)
        self.norm_eps = float(norm_eps)

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads
'''


def _render_tokenization_py() -> str:
    header = (
        '"""Standalone modality-aware tokenizer for HuggingFace AutoTokenizer (trust_remote_code=True)."""\n\n'
        "from __future__ import annotations\n\n"
        "import json\n"
        "import re\n"
        "from pathlib import Path\n"
        "from typing import Any\n\n"
        "from tokenizers import Tokenizer\n\n"
        f"BOS_TOKEN = {BOS_TOKEN!r}\n"
        f"EOS_TOKEN = {EOS_TOKEN!r}\n"
        f"PAD_TOKEN = {PAD_TOKEN!r}\n"
        f"SPECIAL_TOKENS = {SPECIAL_TOKENS!r}\n"
        f"ATOMIC_MODALITY_ENTRIES = {ATOMIC_MODALITY_ENTRIES!r}\n"
    )
    body = r'''
try:
    from transformers import PreTrainedTokenizerBase as _BaseHFTokenizer
except ImportError:  # pragma: no cover

    class _BaseHFTokenizer:  # type: ignore[no-redef]
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)

_SPAN_RE = re.compile(
    r"(\[START_SMILES\].*?\[END_SMILES\]"
    r"|\[START_SELFIES\].*?\[END_SELFIES\]"
    r"|\[START_AMINO\].*?\[END_AMINO\]"
    r"|\[START_DNA\].*?\[END_DNA\])",
    re.DOTALL,
)
_SMILES_TOKEN_RE = re.compile(
    r"(\[[^\]]+\]|Br?|Cl?|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|\?|>|\*|\$|\%[0-9]{2}|[0-9])"
)
_SELFIES_TOKEN_RE = re.compile(r"(\[[^\]]+\]|.)")


class FemtoScienceHFTokenizer(_BaseHFTokenizer):
    """HuggingFace-compatible wrapper preserving FemtoScience modality span tokenization."""

    vocab_files_names = {"tokenizer_file": "tokenizer.json"}

    def __init__(self, tokenizer_object: Tokenizer, mode: str = "modality_aware", **kwargs: Any) -> None:
        self._tok = tokenizer_object
        self.mode = mode
        self._special_id_map = {t: tid for t in SPECIAL_TOKENS if (tid := self._tok.token_to_id(t)) is not None}
        self._special_ids = set(self._special_id_map.values())
        self._atomic_str_to_id: dict[str, int] = {}
        self._atomic_id_to_literal: dict[int, str] = {}
        if mode == "modality_aware":
            for tok_str, literal in ATOMIC_MODALITY_ENTRIES:
                tid = self._tok.token_to_id(tok_str)
                if tid is not None:
                    self._atomic_str_to_id[tok_str] = tid
                    self._atomic_id_to_literal[tid] = literal

        self._bos_id = self._tok.token_to_id(BOS_TOKEN)
        self._eos_id = self._tok.token_to_id(EOS_TOKEN)
        self._pad_id = self._tok.token_to_id(PAD_TOKEN)
        kwargs.setdefault("bos_token", BOS_TOKEN)
        kwargs.setdefault("eos_token", EOS_TOKEN)
        kwargs.setdefault("pad_token", PAD_TOKEN)
        super().__init__(**kwargs)

    @property
    def vocab_size(self) -> int:
        return int(self._tok.get_vocab_size())

    @property
    def bos_token_id(self) -> int:
        return int(self._bos_id)

    @property
    def eos_token_id(self) -> int:
        return int(self._eos_id)

    @property
    def pad_token_id(self) -> int:
        return int(self._pad_id)

    def get_vocab(self) -> dict[str, int]:
        return dict(self._tok.get_vocab())

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str | Path, **kwargs: Any) -> "FemtoScienceHFTokenizer":
        p = Path(pretrained_model_name_or_path)
        if not (p / "tokenizer.json").is_file():  # a Hub repo id, not a local export: fetch the tokenizer files
            from huggingface_hub import snapshot_download

            p = Path(snapshot_download(
                str(pretrained_model_name_or_path),
                revision=kwargs.get("revision"),
                cache_dir=kwargs.get("cache_dir"),
                token=kwargs.get("token"),
                local_files_only=kwargs.get("local_files_only", False),
                allow_patterns=["tokenizer.json", "tokenizer_config.json"],
            ))
        tok = Tokenizer.from_file(str(p / "tokenizer.json"))
        cfg_file = p / "tokenizer_config.json"
        mode = "modality_aware"
        if cfg_file.exists():
            cfg = json.loads(cfg_file.read_text())
            mode = cfg.get("femtoscience_mode", mode)
            kwargs.setdefault("chat_template", cfg.get("chat_template"))
        return cls(tok, mode=mode, **kwargs)

    def save_pretrained(self, save_directory: str | Path, **kwargs: Any) -> tuple[str, ...]:
        del kwargs
        out = Path(save_directory)
        out.mkdir(parents=True, exist_ok=True)
        tok_file = out / "tokenizer.json"
        self._tok.save(str(tok_file))
        return (str(tok_file),)

    def _encode_bpe(self, text: str) -> list[int]:
        return self._tok.encode(text, add_special_tokens=False).ids if text else []

    def _encode_span_body(self, kind: str, body: str) -> list[int]:
        if not body:
            return []
        if kind in {"AMINO", "DNA"}:
            prefix = "AA" if kind == "AMINO" else "DNA"
            ids: list[int] = []
            for ch in body:
                tid = self._atomic_str_to_id.get(f"[{prefix}:{ch}]")
                if tid is not None:
                    ids.append(tid)
                else:
                    ids.extend(self._encode_bpe(ch))
            return ids
        if kind == "SMILES":
            ids = []
            pos = 0
            for m in _SMILES_TOKEN_RE.finditer(body):
                if m.start() > pos:
                    ids.extend(self._encode_bpe(body[pos : m.start()]))
                sym = m.group(0)
                tid = self._atomic_str_to_id.get(f"[SMI:{sym}]")
                ids.extend([tid] if tid is not None else self._encode_bpe(sym))
                pos = m.end()
            if pos < len(body):
                ids.extend(self._encode_bpe(body[pos:]))
            return ids
        if kind == "SELFIES":
            ids = []
            for m in _SELFIES_TOKEN_RE.finditer(body):
                sym = m.group(0)
                tid = self._atomic_str_to_id.get(f"[SF:{sym}]")
                ids.extend([tid] if tid is not None else self._encode_bpe(sym))
            return ids
        return self._encode_bpe(body)

    def encode(self, text: str, add_special_tokens: bool = False, **kwargs: Any) -> list[int]:
        del add_special_tokens, kwargs
        ids: list[int] = []
        if self.mode == "plain_bpe":
            return self._encode_bpe(text)
        pos = 0
        for m in _SPAN_RE.finditer(text):
            if m.start() > pos:
                ids.extend(self._encode_bpe(text[pos : m.start()]))
            span = m.group(0)
            if span.startswith("[START_SMILES]"):
                kind, s_tag, e_tag = "SMILES", "[START_SMILES]", "[END_SMILES]"
            elif span.startswith("[START_SELFIES]"):
                kind, s_tag, e_tag = "SELFIES", "[START_SELFIES]", "[END_SELFIES]"
            elif span.startswith("[START_AMINO]"):
                kind, s_tag, e_tag = "AMINO", "[START_AMINO]", "[END_AMINO]"
            else:
                kind, s_tag, e_tag = "DNA", "[START_DNA]", "[END_DNA]"
            body = span[len(s_tag) : len(span) - len(e_tag)]
            ids.append(self._special_id_map[s_tag])
            ids.extend(self._encode_span_body(kind, body))
            ids.append(self._special_id_map[e_tag])
            pos = m.end()
        if pos < len(text):
            ids.extend(self._encode_bpe(text[pos:]))
        return ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False, **kwargs: Any) -> str:
        del kwargs
        out_parts: list[str] = []
        buf: list[int] = []

        def _flush() -> None:
            if buf:
                out_parts.append(self._tok.decode(buf, skip_special_tokens=False))
                buf.clear()

        for raw_tid in token_ids:
            tid = int(raw_tid)
            if skip_special_tokens and tid in self._special_ids:
                _flush()
                continue
            literal = self._atomic_id_to_literal.get(tid)
            if literal is not None:
                _flush()
                out_parts.append(literal)
            else:
                buf.append(tid)
        _flush()
        return "".join(out_parts)

    def batch_decode(self, sequences: list[list[int]], skip_special_tokens: bool = False, **kwargs: Any) -> list[str]:
        return [self.decode(seq, skip_special_tokens=skip_special_tokens, **kwargs) for seq in sequences]

    def tokenize(self, text: str, **kwargs: Any) -> list[str]:
        del kwargs
        return [self._tok.id_to_token(tid) or "" for tid in self.encode(text)]

    def convert_tokens_to_ids(self, tokens: str | list[str]) -> int | list[int]:
        if isinstance(tokens, str):
            tid = self._tok.token_to_id(tokens)
            return int(self._eos_id if tid is None else tid)
        return [int(self._eos_id if (tid := self._tok.token_to_id(t)) is None else tid) for t in tokens]

    def convert_ids_to_tokens(self, ids: int | list[int], skip_special_tokens: bool = False) -> str | list[str]:
        del skip_special_tokens
        if isinstance(ids, int):
            return self._tok.id_to_token(ids) or ""
        return [self._tok.id_to_token(int(i)) or "" for i in ids]

    def __call__(
        self,
        text: str | list[str],
        *,
        padding: bool = False,
        return_tensors: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kwargs
        single = isinstance(text, str)
        texts = [text] if single else list(text)
        encoded = [self.encode(t) for t in texts]
        if padding or (return_tensors and len(encoded) > 1):
            width = max((len(seq) for seq in encoded), default=0)
            input_ids = [seq + [self.pad_token_id] * (width - len(seq)) for seq in encoded]
            attn_mask = [[1] * len(seq) + [0] * (width - len(seq)) for seq in encoded]
        else:
            input_ids = encoded[0] if (single and return_tensors is None) else encoded
            attn_mask = [1] * len(encoded[0]) if (single and return_tensors is None) else [[1] * len(seq) for seq in encoded]
        if return_tensors == "pt":
            import torch

            return {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
            }
        return {"input_ids": input_ids, "attention_mask": attn_mask}

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        add_generation_prompt: bool = False,
        tokenize: bool = False,
        **kwargs: Any,
    ) -> str | list[int]:
        del kwargs
        chunks = [f"<|im_start|>{m.get('role', 'user')}\n{m.get('content', '')}<|im_end|>\n" for m in messages]
        if add_generation_prompt:
            chunks.append("<|im_start|>assistant\n")
        rendered = "".join(chunks)
        return self.encode(rendered) if tokenize else rendered
'''
    return header + body


_MODELING_PY = '''"""Standalone FemtoScienceMoE architecture for HuggingFace AutoModelForCausalLM."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .configuration_femtoscience import FemtoScienceConfig

try:
    import transformers as _transformers

    _TRANSFORMERS_MAJOR = int(_transformers.__version__.split(".")[0])
except Exception:  # pragma: no cover
    _TRANSFORMERS_MAJOR = 0

try:
    from transformers import PreTrainedModel as _BasePreTrainedModel
    from transformers.cache_utils import DynamicCache as _DynamicCache
    from transformers.generation import GenerationMixin as _GenerationMixin
    from transformers.modeling_outputs import CausalLMOutputWithPast as _HFOutput
except ImportError:  # pragma: no cover

    class _BasePreTrainedModel(nn.Module):  # type: ignore[no-redef]
        config_class = FemtoScienceConfig

        def __init__(self, config: FemtoScienceConfig) -> None:
            super().__init__()
            self.config = config

    class _GenerationMixin:  # type: ignore[no-redef]
        pass

    class _DynamicCache:  # type: ignore[no-redef]
        """Minimal stand-in for transformers' DynamicCache (per-layer K/V concatenated along the sequence)."""

        def __init__(self) -> None:
            self._kv: list[tuple[torch.Tensor, torch.Tensor]] = []

        def get_seq_length(self, layer_idx: int = 0) -> int:
            return self._kv[layer_idx][0].shape[2] if len(self._kv) > layer_idx else 0

        def update(self, k: torch.Tensor, v: torch.Tensor, layer_idx: int, *args: Any, **kwargs: Any):
            if len(self._kv) <= layer_idx:
                self._kv.append((k, v))
            else:
                pk, pv = self._kv[layer_idx]
                self._kv[layer_idx] = (torch.cat([pk, k], dim=2), torch.cat([pv, v], dim=2))
            return self._kv[layer_idx]

    @dataclass
    class _HFOutput:  # type: ignore[no-redef]
        loss: torch.Tensor | None = None
        logits: torch.Tensor | None = None
        cache: Any = None

        @property
        def past_key_values(self) -> Any:
            return self.cache

# transformers >= 5.x names the KV cache `cache` (kwarg and output field); earlier versions use `past_key_values`.
_CACHE_FIELD = "cache" if "cache" in getattr(_HFOutput, "__dataclass_fields__", {}) else "past_key_values"


def _as_cache(cache: Any) -> Any:
    """Accept a Cache object, or a legacy per-layer list of (key, value) tuples, and return a Cache."""
    if cache is None or not isinstance(cache, (list, tuple)):
        return cache
    out = _DynamicCache()
    for layer_idx, (k, v) in enumerate(cache):
        out.update(k, v, layer_idx)
    return out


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


def _precompute_rope(head_dim: int, max_seq_len: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    pos = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def _apply_rope(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, position_ids: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    c = cos[position_ids].unsqueeze(1).to(q.dtype)
    s = sin[position_ids].unsqueeze(1).to(q.dtype)

    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)

    return _rot(q), _rot(k)


class GatedGQA(nn.Module):
    def __init__(self, cfg: FemtoScienceConfig, layer_idx: int = 0) -> None:
        super().__init__()
        d = cfg.d_model
        self.layer_idx = layer_idx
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
        else:
            self.gate_proj = None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        cache: Any = None,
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
        q, k = _apply_rope(q, k, cos, sin, position_ids)

        if cache is not None:
            k, v = cache.update(k, v, self.layer_idx)
        kv_len = k.shape[2]
        past_len = kv_len - seqlen

        sdpa_mask = None
        use_causal = past_len == 0 and attention_mask is None
        if attention_mask is not None or (past_len > 0 and seqlen > 1):
            q_pos = torch.arange(past_len, kv_len, device=q.device)[:, None]
            k_pos = torch.arange(kv_len, device=q.device)[None, :]
            causal = (q_pos >= k_pos).unsqueeze(0)
            if attention_mask is not None:
                valid = attention_mask[:, -kv_len:].bool()
                self_diag = (q_pos == k_pos).unsqueeze(0) & (~valid[:, past_len:, None])
                sdpa_mask = ((causal & valid[:, None, :]) | self_diag).unsqueeze(1)
            else:
                sdpa_mask = causal.unsqueeze(1)
            use_causal = False

        if self.n_rep > 1 and not q.is_cuda:
            k_in = k.repeat_interleave(self.n_rep, dim=1)
            v_in = v.repeat_interleave(self.n_rep, dim=1)
            out = F.scaled_dot_product_attention(q, k_in, v_in, attn_mask=sdpa_mask, is_causal=use_causal)
        else:
            out = F.scaled_dot_product_attention(
                q, k, v, attn_mask=sdpa_mask, is_causal=use_causal, enable_gqa=(self.n_rep > 1)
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
    def __init__(self, cfg: FemtoScienceConfig) -> None:
        super().__init__()
        self.n_experts = cfg.n_experts
        self.top_k = cfg.num_experts_per_tok
        self.shared_expert = SwiGLU(cfg.d_model, cfg.d_ff_shared)
        self.router = nn.Linear(cfg.d_model, cfg.n_experts, bias=False)
        self.w1 = nn.Parameter(torch.empty(cfg.n_experts, cfg.d_ff_expert, cfg.d_model))
        self.w3 = nn.Parameter(torch.empty(cfg.n_experts, cfg.d_ff_expert, cfg.d_model))
        self.w2 = nn.Parameter(torch.empty(cfg.n_experts, cfg.d_model, cfg.d_ff_expert))
        self.register_buffer("e_bias", torch.zeros(cfg.n_experts, dtype=torch.float32))

    def _apply(self, fn, recurse=True):  # type: ignore[override]
        # Keep the MoE routing bias in fp32 under model.to(bf16)/half(): it ranks near-tied
        # expert scores, and rounding it to bf16 flips routing decisions.
        bias = self._buffers.get("e_bias")
        out = super()._apply(fn, recurse)
        new = self._buffers.get("e_bias")
        if bias is not None and new is not None and new.dtype != torch.float32:
            self._buffers["e_bias"] = bias.to(device=new.device, dtype=torch.float32)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, d = x.shape
        n_tok = bsz * seqlen
        x_flat = x.reshape(n_tok, d)
        scores = torch.sigmoid(self.router(x_flat).float())
        _, topk_idx = torch.topk(scores + self.e_bias, self.top_k, dim=-1)
        topk_w = scores.gather(-1, topk_idx)
        topk_w = (topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)).to(x.dtype)

        flat_exp = topk_idx.reshape(-1)
        expert_counts = torch.zeros(self.n_experts, device=x.device, dtype=torch.int32)
        expert_counts.scatter_add_(0, flat_exp, torch.ones_like(flat_exp, dtype=torch.int32))
        tok_idx = torch.arange(n_tok, device=x.device).unsqueeze(1).expand(n_tok, self.top_k).reshape(-1)
        order = torch.argsort(flat_exp.to(torch.int32))
        sorted_tok = tok_idx[order]
        sorted_w = topk_w.reshape(-1, 1)[order]
        x_sorted = x_flat[sorted_tok]

        if x_sorted.is_cuda and x_sorted.dtype == torch.bfloat16 and hasattr(F, "grouped_mm"):
            offs = torch.cumsum(expert_counts, dim=0, dtype=torch.int32)
            h = F.silu(F.grouped_mm(x_sorted, self.w1.transpose(-2, -1).to(torch.bfloat16), offs=offs))
            h = h * F.grouped_mm(x_sorted, self.w3.transpose(-2, -1).to(torch.bfloat16), offs=offs)
            y_sorted = F.grouped_mm(h, self.w2.transpose(-2, -1).to(torch.bfloat16), offs=offs).to(x.dtype)
        else:
            y_sorted = torch.empty_like(x_sorted)
            start = 0
            for e, c in enumerate(expert_counts.tolist()):
                if c == 0:
                    continue
                end = start + c
                xe = x_sorted[start:end]
                h = F.silu(F.linear(xe, self.w1[e])) * F.linear(xe, self.w3[e])
                y_sorted[start:end] = F.linear(h, self.w2[e])
                start = end

        y_flat = torch.zeros_like(x_flat)
        y_flat.index_add_(0, sorted_tok, (y_sorted * sorted_w).to(x_flat.dtype))
        return y_flat.view(bsz, seqlen, d) + self.shared_expert(x)


class TransformerBlock(nn.Module):
    def __init__(self, cfg: FemtoScienceConfig, *, is_moe: bool, layer_idx: int = 0) -> None:
        super().__init__()
        self.norm_1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = GatedGQA(cfg, layer_idx)
        self.norm_2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.ffn: nn.Module = MoELayer(cfg) if is_moe else SwiGLU(cfg.d_model, cfg.d_ff_dense)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        attention_mask: torch.Tensor | None = None,
        cache: Any = None,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm_1(x), cos, sin, position_ids, attention_mask=attention_mask, cache=cache)
        return x + self.ffn(self.norm_2(x))


class FemtoScienceMoEForCausalLM(_BasePreTrainedModel, _GenerationMixin):
    config_class = FemtoScienceConfig
    _no_split_modules = ["TransformerBlock"]
    # KV cache is a transformers Cache (DynamicCache); flags read by transformers 4.x generate().
    _supports_cache_class = True
    _supports_dynamic_cache = True
    _supports_static_cache = False
    # MoE routing biases select experts by ranking near-tied scores; keep them fp32 under bf16.
    # transformers >= 5 needs this hint for from_pretrained(dtype=bf16); 4.x only accepts module
    # names here, and MoELayer._apply keeps the buffer fp32 there.
    _keep_in_fp32_modules = ["e_bias"] if _TRANSFORMERS_MAJOR >= 5 else None

    def __init__(self, config: FemtoScienceConfig) -> None:
        super().__init__(config)
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(config, is_moe=(i > 0), layer_idx=i) for i in range(config.n_layers)]
        )
        self.norm_f = RMSNorm(config.d_model, config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        # RoPE tables are computed lazily on the input's device (not registered buffers): with
        # transformers >= 5, from_pretrained builds the module on the meta device and never
        # materialises non-persistent buffers created in __init__.
        self._rope_cache: tuple[torch.Tensor, torch.Tensor] | None = None
        if hasattr(self, "post_init"):  # transformers >= 5 requires post_init() bookkeeping
            self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        # Weights always come from the checkpoint; keep HF's init hook a no-op so that
        # from_pretrained never re-initialises routing biases or norms.
        return

    def _ensure_rope(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        cache = self._rope_cache
        if cache is None or cache[0].shape[0] < seq_len or cache[0].device != device:
            cos, sin = _precompute_rope(self.config.head_dim, seq_len, self.config.rope_theta)
            self._rope_cache = (cos.to(device), sin.to(device))
        return self._rope_cache

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        cache: Any = None,
        labels: torch.Tensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int = 0,
        **kwargs: Any,
    ) -> _HFOutput:
        # `past_key_values` is the pre-5.x name of `cache` (transformers 4.x generate() still passes it).
        legacy = kwargs.pop("past_key_values", None)
        if cache is None:
            cache = legacy
        cache = _as_cache(cache)
        if use_cache and cache is None:
            cache = _DynamicCache()
        if use_cache is False:
            cache = None
        bsz, seqlen = input_ids.shape
        past_len = cache.get_seq_length() if cache is not None else 0
        if position_ids is None:
            position_ids = (
                torch.arange(past_len, past_len + seqlen, device=input_ids.device, dtype=torch.long)
                .unsqueeze(0)
                .expand(bsz, seqlen)
            )
        cos, sin = self._ensure_rope(max(past_len + seqlen, self.config.seq_len), input_ids.device)

        h = self.tok_emb(input_ids)
        for blk in self.blocks:
            h = blk(h, cos, sin, position_ids, attention_mask=attention_mask, cache=cache)

        if logits_to_keep and labels is None:  # generate() only needs the last position(s)
            h = h[:, -logits_to_keep:, :]
        logits = self.lm_head(self.norm_f(h))
        loss = None
        if labels is not None and seqlen > 1:
            loss = F.cross_entropy(
                logits[:, :-1, :].reshape(-1, logits.shape[-1]).float(),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
        return _HFOutput(**{"loss": loss, "logits": logits, _CACHE_FIELD: cache})
'''


def _import_local_module(name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(name, file_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def export_hf_model(
    ckpt_path: Path,
    tokenizer_path: Path,
    out_dir: Path,
    *,
    dtype: str = "bf16",
    keep_mtp: bool = False,
    verify: bool = True,
) -> dict[str, Any]:
    """Export native FemtoScience checkpoint + tokenizer into standalone HF auto_map bundle."""
    native_model, _ = load_model_from_checkpoint(ckpt_path, "cpu")
    tok = FemtoScienceTokenizer.load(tokenizer_path)
    return export_hf_from_model(
        native_model, tok, out_dir, dtype=dtype, keep_mtp=keep_mtp, verify=verify
    )


def export_hf_from_model(
    native_model: Any,
    tok: FemtoScienceTokenizer,
    out_dir: Path,
    *,
    dtype: str = "bf16",
    keep_mtp: bool = False,
    verify: bool = True,
) -> dict[str, Any]:
    """Write an HF auto_map bundle (weights, config, remote code, tokenizer) from a loaded model."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    native_model.eval()

    target_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
    raw_sd = native_model.state_dict()
    export_sd = {}
    for k, v in raw_sd.items():
        if not keep_mtp and k.startswith("mtp."):
            continue
        if "e_bias" in k:
            export_sd[k] = v.detach().to(torch.float32).clone()
        else:
            export_sd[k] = v.detach().to(target_dtype).clone()

    weight_format = "pytorch_model.bin"
    try:
        from safetensors.torch import save_file

        save_file(export_sd, str(out_dir / "model.safetensors"))
        weight_format = "model.safetensors"
    except ImportError:
        torch.save(export_sd, out_dir / "pytorch_model.bin")

    (out_dir / "configuration_femtoscience.py").write_text(_CONFIGURATION_PY)
    (out_dir / "tokenization_femtoscience.py").write_text(_render_tokenization_py())
    (out_dir / "modeling_femtoscience.py").write_text(_MODELING_PY)
    tok._tok.save(str(out_dir / "tokenizer.json"))

    cfg_dict = dataclasses.asdict(native_model.cfg)
    # transformers reserves `top_k` for sampling; the HF config calls the router's fan-out num_experts_per_tok.
    cfg_dict["num_experts_per_tok"] = cfg_dict.pop("top_k")
    # Likewise `use_mtp` would switch on transformers' own MTP decoding, which this remote code does not implement.
    cfg_dict["mtp_head"] = cfg_dict.pop("use_mtp")
    cfg_json = {
        "architectures": ["FemtoScienceMoEForCausalLM"],
        "model_type": "femtoscience_moe",
        "auto_map": {
            "AutoConfig": "configuration_femtoscience.FemtoScienceConfig",
            "AutoModelForCausalLM": "modeling_femtoscience.FemtoScienceMoEForCausalLM",
            "AutoTokenizer": ["tokenization_femtoscience.FemtoScienceHFTokenizer", None],
        },
        "torch_dtype": {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}[dtype],
        "bos_token_id": tok.bos_id,
        "eos_token_id": tok.eos_id,
        "pad_token_id": tok.pad_id,
        **cfg_dict,
    }
    (out_dir / "config.json").write_text(json.dumps(cfg_json, indent=2))

    chat_template = (
        "{% for message in messages %}"
        "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
    )
    tok_cfg = {
        "tokenizer_class": "FemtoScienceHFTokenizer",
        "auto_map": {"AutoTokenizer": ["tokenization_femtoscience.FemtoScienceHFTokenizer", None]},
        "femtoscience_mode": tok.mode,
        "bos_token": BOS_TOKEN,
        "eos_token": EOS_TOKEN,
        "pad_token": PAD_TOKEN,
        "chat_template": chat_template,
    }
    (out_dir / "tokenizer_config.json").write_text(json.dumps(tok_cfg, indent=2))
    (out_dir / "generation_config.json").write_text(
        json.dumps({"bos_token_id": tok.bos_id, "eos_token_id": tok.eos_id, "pad_token_id": tok.pad_id}, indent=2)
    )

    report: dict[str, Any] = {
        "out_dir": str(out_dir),
        "weight_file": weight_format,
        "dtype": dtype,
        "num_tensors": len(export_sd),
    }

    if verify:
        pkg_name = f"_femtoscience_hf_verify_{out_dir.name}".replace("-", "_")
        pkg_type = type(sys)("pkg")
        pkg_type.__path__ = [str(out_dir)]  # type: ignore[attr-defined]
        sys.modules[pkg_name] = pkg_type
        cfg_mod = _import_local_module(f"{pkg_name}.configuration_femtoscience", out_dir / "configuration_femtoscience.py")
        tok_mod = _import_local_module(f"{pkg_name}.tokenization_femtoscience", out_dir / "tokenization_femtoscience.py")
        mdl_mod = _import_local_module(f"{pkg_name}.modeling_femtoscience", out_dir / "modeling_femtoscience.py")

        hf_tok = tok_mod.FemtoScienceHFTokenizer.from_pretrained(out_dir)
        samples = [
            "Aspirin [START_SMILES]CC(=O)Oc1ccccc1C(=O)O[END_SMILES] MW=180.16",
            "Protein [START_AMINO]MKTVRQERLKSIV[END_AMINO] in E. coli",
            "DNA [START_DNA]ATGCGATACGCT[END_DNA]",
            "<|im_start|>user\nCompute 2+2.<|im_end|>\n<|im_start|>assistant\n<|think|>4<|/think|>4<|im_end|>\n",
        ]
        for s in samples:
            assert hf_tok.encode(s) == tok.encode(s, add_bos=False), f"HF tokenizer mismatch on {s}"
            assert hf_tok.decode(hf_tok.encode(s)) == s

        hf_cfg = cfg_mod.FemtoScienceConfig(**{k: v for k, v in cfg_json.items() if k not in {"architectures", "auto_map", "model_type", "torch_dtype"}})
        hf_model = mdl_mod.FemtoScienceMoEForCausalLM(hf_cfg)
        if weight_format == "model.safetensors":
            from safetensors.torch import load_file

            loaded = load_file(str(out_dir / "model.safetensors"))
        else:
            loaded = torch.load(out_dir / "pytorch_model.bin", map_location="cpu", weights_only=True)
        hf_model.load_state_dict(loaded, strict=True)
        hf_model.float().eval()
        # Reference: the native architecture loaded with exactly the exported tensors (bf16 weights,
        # fp32 MoE routing biases), both run in fp32. Casting the original model with
        # `.to(bf16)` would also round e_bias, which flips near-tied top-k routing decisions in a
        # trained model and makes the comparison meaningless.
        from femtoscience.model import FemtoScienceMoE

        ref_cfg = dataclasses.replace(native_model.cfg, use_mtp=False, use_grouped_mm=False)
        native_cmp = FemtoScienceMoE(ref_cfg)
        native_cmp.load_state_dict(loaded, strict=True)
        native_cmp.float().eval()

        torch.manual_seed(0)
        real = [tok.encode(s, add_bos=False) for s in samples]
        width = max(len(r) for r in real)
        x_real = torch.tensor([r + [tok.eos_id] * (width - len(r)) for r in real])
        x_rand = torch.randint(0, tok.vocab_size, (2, 16))
        max_diff = 0.0
        with torch.no_grad():
            for x in (x_real, x_rand):
                ref_logits = native_cmp(x)["logits"].float()
                hf_logits = hf_model(x).logits.float()
                max_diff = max(max_diff, float((ref_logits - hf_logits).abs().max().item()))
        report["verified"] = True
        report["max_logit_diff"] = max_diff
        tol = 1e-3
        assert max_diff < tol, f"HF exported logit mismatch {max_diff} >= {tol}"

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Export FemtoScience checkpoint to standalone HF repo")
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    parser.add_argument("--keep-mtp", action="store_true")
    parser.add_argument("--no-verify", action="store_true")
    args = parser.parse_args()

    res = export_hf_model(
        args.ckpt,
        args.tokenizer,
        args.out_dir,
        dtype=args.dtype,
        keep_mtp=args.keep_mtp,
        verify=not args.no_verify,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
