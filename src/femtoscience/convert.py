"""Convert a native FemtoScience training checkpoint (.pt with optimizer state) into a release directory.

Output (bf16 safetensors, no optimizer state)::

    out_dir/
      model.safetensors        trunk weights (bf16, MoE e_bias in fp32)
      mtp.safetensors          MTP-1 head (bf16), loadable with femtoscience.hub.load_pretrained
      config.json              ModelConfig + HF auto_map (trust_remote_code)
      configuration_femtoscience.py  \
      modeling_femtoscience.py        > standalone HF remote code (no femtoscience install needed)
      tokenization_femtoscience.py   /
      tokenizer.json, tokenizer_config.json, femtoscience_meta.json, generation_config.json
      training_metadata.json   stage, step, tokens, and sanitized training hyperparameters
      checksums.sha256

Usage::

    python -m femtoscience.convert --ckpt runs/femtoscience_s3/step_0019073.pt \
        --tokenizer data/corpus_v1_modal/tokenizer --out-dir release/stage3 \
        --stage stage3_cooldown --cumulative-tokens 250e9

The checkpoint is memory-mapped, so peak RAM is roughly 3x the fp32 model size (~12 GB for
FemtoScience) rather than the full ~8.5 GB checkpoint plus copies.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import torch

from femtoscience.export_hf import export_hf_from_model
from femtoscience.hub import MTP_FILE, TRUNK_FILE, config_from_dict, load_pretrained, split_state_dict
from femtoscience.model import FemtoScienceMoE
from femtoscience.tokenizer import FemtoScienceTokenizer

# Training-run arguments that are pure hyperparameters (safe to publish). Paths, run names,
# W&B settings and resume bookkeeping are dropped.
_PUBLIC_ARGS = (
    "model_preset",
    "stage",
    "eval_stage",
    "max_steps",
    "warmup_steps",
    "decay_steps",
    "decay_type",
    "batch_size",
    "grad_accum",
    "seq_len",
    "lr",
    "muon_lr",
    "weight_decay",
    "optimizer",
    "doc_mask",
    "moe_bias_lr",
    "seq_aux_alpha",
    "min_lr_ratio",
    "reset_step",
    "compile",
    "seed",
)


# The released run was trained before the project was renamed to FemtoScience.
_LEGACY_NAMES = {"scigal_1b_moe": "femtoscience_1b_moe"}


def sanitize_args(args: dict[str, Any]) -> dict[str, Any]:
    out = {k: args[k] for k in _PUBLIC_ARGS if k in args}
    if isinstance(out.get("model_preset"), str):
        out["model_preset"] = _LEGACY_NAMES.get(out["model_preset"], out["model_preset"])
    return out


_QUALITY_SAMPLE = (
    "The Michaelis-Menten equation relates the initial rate of an enzyme-catalysed reaction to the "
    "substrate concentration: v = Vmax [S] / (Km + [S]). When [S] equals Km, the rate is half of Vmax.\n"
    "Aspirin ([START_SMILES]CC(=O)Oc1ccccc1C(=O)O[END_SMILES]) irreversibly acetylates a serine residue "
    "in cyclooxygenase.\n"
    "def gc_content(seq: str) -> float:\n    return (seq.count('G') + seq.count('C')) / max(1, len(seq))\n"
    "Organism: Escherichia coli\n[START_AMINO]MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG[END_AMINO]\n"
    "Let x^2 - 5x + 6 = 0. Factoring gives (x - 2)(x - 3) = 0, so x = 2 or x = 3."
)


def _nll(model: FemtoScienceMoE, ids: torch.Tensor) -> float:
    logits = model(ids)["logits"][:, :-1].float()
    return float(torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1)))


def _sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def convert_checkpoint(
    ckpt_path: Path,
    tokenizer_dir: Path,
    out_dir: Path,
    *,
    stage: str | None = None,
    cumulative_tokens: float | None = None,
    world_size: int | None = None,
    keep_mtp: bool = True,
    verify: bool = True,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    cfg = config_from_dict(ckpt["model_cfg"], use_grouped_mm=False)
    model = FemtoScienceMoE(cfg)
    model.load_state_dict(ckpt["model"])
    model.eval()
    step = int(ckpt.get("step", -1))
    train_args = sanitize_args(ckpt.get("args", {}))
    native_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    del ckpt  # drop the optimizer-state mmap

    tok = FemtoScienceTokenizer.load(tokenizer_dir)

    # 1) HF bundle: model.safetensors (trunk only) + config + remote code + tokenizer.
    #    export_hf_from_model verifies tokenizer round-trips and HF-vs-native logit parity.
    dont_write = sys.dont_write_bytecode
    sys.dont_write_bytecode = True  # verification imports the remote-code files from out_dir
    try:
        report = export_hf_from_model(model, tok, out_dir, dtype="bf16", keep_mtp=False, verify=verify)
    finally:
        sys.dont_write_bytecode = dont_write
        shutil.rmtree(out_dir / "__pycache__", ignore_errors=True)
    for meta_name in ("femtoscience_meta.json", "scigal_meta.json"):  # second: pre-rename tokenizer dirs
        meta_src = Path(tokenizer_dir) / meta_name
        if meta_src.exists():
            shutil.copy2(meta_src, out_dir / "femtoscience_meta.json")
            break

    # 2) MTP-1 head as a side file (HF remote code ignores it; femtoscience.hub loads it).
    trunk_sd, mtp_sd = split_state_dict(native_sd)
    if keep_mtp and mtp_sd:
        from safetensors.torch import save_file

        save_file(mtp_sd, str(out_dir / MTP_FILE), metadata={"format": "pt"})
    report["mtp_tensors"] = len(mtp_sd) if keep_mtp else 0

    # 3) Native round-trip: release dir -> femtoscience.hub -> logits match the bf16-cast original.
    if verify:
        reloaded, _ = load_pretrained(out_dir, "cpu", load_mtp=keep_mtp)
        reloaded = reloaded.float().eval()
        ref = FemtoScienceMoE(cfg)
        ref.load_state_dict({**trunk_sd, **(mtp_sd if cfg.use_mtp else {})})
        ref = ref.float().eval()
        torch.manual_seed(0)
        x = torch.randint(0, cfg.vocab_size, (2, 32))
        with torch.no_grad():
            diff = (reloaded(x)["logits"] - ref(x)["logits"]).abs().max().item()
        report["native_roundtrip_max_logit_diff"] = float(diff)
        assert diff < 1e-4, f"native round-trip mismatch {diff}"

        # 4) bf16 release quality: next-token NLL on a fixed multi-domain sample, original fp32
        #    weights vs the released bf16 weights (fp32 compute for both).
        ids = torch.tensor([tok.encode(_QUALITY_SAMPLE, add_bos=False)[: cfg.seq_len]])
        with torch.no_grad():
            nll_fp32 = _nll(model.float().eval(), ids)
            nll_bf16 = _nll(reloaded, ids)
        report["quality_sample_tokens"] = int(ids.shape[1])
        report["nll_fp32_weights"] = nll_fp32
        report["nll_bf16_release"] = nll_bf16
        assert abs(nll_bf16 - nll_fp32) < 0.05, f"bf16 release changes sample NLL by {nll_bf16 - nll_fp32:.4f}"

    pcounts = cfg.param_counts()
    # world_size is not stored in the checkpoint (FemtoScience was trained on 8 GPUs).
    tokens_per_step = None
    if world_size and {"batch_size", "grad_accum"} <= train_args.keys():
        tokens_per_step = train_args["batch_size"] * train_args["grad_accum"] * cfg.seq_len * world_size
    meta = {
        "model": "FemtoScience",
        "stage": stage or train_args.get("stage"),
        "step": step,
        "cumulative_train_tokens": int(cumulative_tokens) if cumulative_tokens else None,
        "context_length": cfg.seq_len,
        "param_counts": pcounts,
        "tokens_per_step": tokens_per_step,
        "train_args": train_args,
        "tokenizer_hash": tok.content_hash(),
    }
    (out_dir / "training_metadata.json").write_text(json.dumps(meta, indent=2))

    files = sorted(p for p in out_dir.iterdir() if p.is_file() and p.name != "checksums.sha256")
    lines = [f"{_sha256(p)}  {p.name}" for p in files]
    (out_dir / "checksums.sha256").write_text("\n".join(lines) + "\n")
    report.update(
        {
            "step": step,
            "stage": meta["stage"],
            "files": {p.name: p.stat().st_size for p in files},
            "trunk_file": TRUNK_FILE,
        }
    )
    return report


def main() -> None:
    p = argparse.ArgumentParser(description="Convert a FemtoScience .pt checkpoint to a bf16 safetensors release dir")
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--stage", type=str, default=None, help="Stage label stored in training_metadata.json")
    p.add_argument("--cumulative-tokens", type=float, default=None)
    p.add_argument("--world-size", type=int, default=None, help="GPUs used in training (for tokens/step)")
    p.add_argument("--no-mtp", action="store_true", help="Do not write mtp.safetensors")
    p.add_argument("--no-verify", action="store_true")
    args = p.parse_args()
    report = convert_checkpoint(
        args.ckpt,
        args.tokenizer,
        args.out_dir,
        stage=args.stage,
        cumulative_tokens=args.cumulative_tokens,
        world_size=args.world_size,
        keep_mtp=not args.no_mtp,
        verify=not args.no_verify,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
