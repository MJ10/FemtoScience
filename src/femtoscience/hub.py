"""Load FemtoScience weights from a native training checkpoint (.pt) or a release directory.

A *release directory* is what ``python -m femtoscience.convert`` writes (and what is uploaded to the
Hugging Face Hub)::

    config.json            # ModelConfig fields + HF auto_map metadata
    model.safetensors      # trunk weights (bf16; MoE routing biases kept in fp32)
    mtp.safetensors        # optional MTP-1 head (for speculative decoding / continued pretraining)
    tokenizer.json         # FemtoScience modality-aware 65k tokenizer
    femtoscience_meta.json       # tokenizer mode metadata

``load_pretrained`` accepts either form and returns a native :class:`femtoscience.model.FemtoScienceMoE`.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Any

import torch

from femtoscience.model import FemtoScienceMoE, ModelConfig

_CFG_FIELDS = {f.name for f in dataclasses.fields(ModelConfig)}

TRUNK_FILE = "model.safetensors"
MTP_FILE = "mtp.safetensors"


def config_from_dict(d: dict[str, Any], **overrides: Any) -> ModelConfig:
    """Build a ModelConfig from a dict that may carry extra (HF) keys.

    HF ``config.json`` files name two fields differently, because transformers reserves ``top_k`` and
    ``use_mtp`` for generation: ``num_experts_per_tok`` (= ``top_k``) and ``mtp_head`` (= ``use_mtp``).
    Bundles exported before that rename use the native names, which are still accepted.
    """
    d = dict(d)
    for hf_name, native in (("num_experts_per_tok", "top_k"), ("mtp_head", "use_mtp")):
        if hf_name in d:
            d.setdefault(native, d.pop(hf_name))
    kwargs = {k: v for k, v in d.items() if k in _CFG_FIELDS}
    kwargs.update({k: v for k, v in overrides.items() if v is not None})
    return ModelConfig(**kwargs)


def split_state_dict(
    state_dict: dict[str, torch.Tensor], dtype: torch.dtype = torch.bfloat16
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Split a native state dict into (trunk, mtp) tensors cast for release.

    MoE routing biases (``e_bias``) stay fp32: they are tiny and select experts by
    ranking, so bf16 rounding could flip near-tied routing decisions.
    """
    trunk: dict[str, torch.Tensor] = {}
    mtp: dict[str, torch.Tensor] = {}
    for k, v in state_dict.items():
        t = v.detach()
        t = t.to(torch.float32) if "e_bias" in k else t.to(dtype)
        (mtp if k.startswith("mtp.") else trunk)[k] = t.contiguous().clone()
    return trunk, mtp


def _load_release_dir(
    path: Path, device: str | torch.device, *, load_mtp: bool
) -> tuple[FemtoScienceMoE, dict[str, Any]]:
    from safetensors.torch import load_file

    meta = json.loads((path / "config.json").read_text())
    has_mtp = (path / MTP_FILE).exists()
    use_mtp = bool(meta.get("mtp_head", meta.get("use_mtp", False))) and has_mtp and load_mtp
    cfg = config_from_dict(meta, use_mtp=use_mtp)
    if torch.device(device).type != "cuda":
        cfg = dataclasses.replace(cfg, use_grouped_mm=False)
    model = FemtoScienceMoE(cfg)
    sd = load_file(str(path / TRUNK_FILE))
    if use_mtp:
        sd.update(load_file(str(path / MTP_FILE)))
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # Non-persistent buffers (RoPE tables) are not in the state dict; anything else is an error.
    if unexpected or missing:
        raise RuntimeError(f"Weight mismatch loading {path}: missing={missing} unexpected={unexpected}")
    return model.to(device), meta


def cast_for_inference(model: FemtoScienceMoE, dtype: torch.dtype) -> FemtoScienceMoE:
    """Cast weights to ``dtype`` but keep MoE routing biases (``e_bias``) in fp32, as in training."""
    model.to(dtype)
    for mod in model.modules():
        if isinstance(getattr(mod, "e_bias", None), torch.Tensor):
            mod.e_bias = mod.e_bias.float()
    return model


def load_pretrained(
    path: str | Path,
    device: str | torch.device = "cpu",
    *,
    load_mtp: bool = True,
) -> tuple[FemtoScienceMoE, dict[str, Any]]:
    """Load a FemtoScience model from a ``.pt`` training checkpoint or a release directory.

    Returns ``(model, metadata)``. For ``.pt`` files the metadata is the checkpoint dict minus
    the model/optimizer tensors; for release dirs it is the parsed ``config.json``.
    """
    path = Path(path)
    if path.is_dir():
        return _load_release_dir(path, device, load_mtp=load_mtp)
    ckpt = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    cfg = config_from_dict(ckpt["model_cfg"])
    if torch.device(device).type != "cuda":
        cfg = dataclasses.replace(cfg, use_grouped_mm=False)
    model = FemtoScienceMoE(cfg)
    model.load_state_dict(ckpt["model"])
    meta = {k: v for k, v in ckpt.items() if k not in {"model", "optimizer"}}
    return model.to(device), meta
