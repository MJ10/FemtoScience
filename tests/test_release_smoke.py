"""End-to-end CPU smoke test of the release path.

tokenizer -> uint16 shards -> 2-stage WSD training (4K-style stage, then a longer-context
doc-masked cooldown with frozen MoE biases) -> .pt checkpoint -> bf16 safetensors release
dir -> reload with femtoscience.hub and through the standalone HF remote code.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest
import torch

from femtoscience import train as train_mod
from femtoscience.convert import convert_checkpoint, sanitize_args
from femtoscience.data.prepare import _iter_synthetic_smoke_records, prepare_domain_shards
from femtoscience.hub import load_pretrained, split_state_dict
from femtoscience.model import FemtoScienceMoE, ModelConfig
from femtoscience.tokenizer import FemtoScienceTokenizer

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ("papers", "chemistry", "proteins", "dna")


def test_femtoscience_1b_moe_param_counts() -> None:
    cfg = ModelConfig.from_toml(ROOT / "configs" / "models.toml", "femtoscience_1b_moe")
    pc = cfg.param_counts()
    assert round(pc["total"] / 1e6, 2) == 994.04
    assert round(pc["total_no_mtp"] / 1e6, 2) == 980.41
    assert round(pc["active_compute"] / 1e6, 2) == 229.10
    assert round(pc["active_non_emb"] / 1e6, 2) == 161.99


def test_release_stage_weights_sum_to_one() -> None:
    import tomllib

    mix = tomllib.loads((ROOT / "configs" / "data_mix.toml").read_text())
    for stage in ("stage1_pretrain", "stage2_midtrain", "stage3_anneal", "ablation_2b"):
        assert abs(sum(mix["stages"][stage]["weights"].values()) - 1.0) < 1e-9, stage
    budget = sum(mix["stages"][s]["target_tokens"] for s in ("stage1_pretrain", "stage2_midtrain", "stage3_anneal"))
    assert budget == 250_000_000_000


def test_sanitize_args_drops_paths() -> None:
    raw = {"lr": 6e-4, "data_root": "/some/private/path", "run_dir": "/x", "wandb_project": "p", "seq_len": 16384}
    assert sanitize_args(raw) == {"lr": 6e-4, "seq_len": 16384}


def _build_tiny_corpus(tmp_path: Path) -> tuple[Path, Path]:
    docs = [
        r.get("body") or r.get("text") or r.get("sequence") or ""
        for d in DOMAINS
        for r in _iter_synthetic_smoke_records(d, 20)
    ]
    docs += ["[START_AMINO]MKTVRQERLKSIV[END_AMINO]", "[START_DNA]ATGCGATACGCT[END_DNA]"]
    tok = FemtoScienceTokenizer.train([str(x) for x in docs if x], vocab_size=2048, mode="modality_aware", min_frequency=1)
    tok_dir = tmp_path / "tokenizer"
    tok.save(tok_dir)
    data_root = tmp_path / "data"
    for dom in DOMAINS:
        prepare_domain_shards(
            domain=dom,
            tokenizer=tok,
            out_dir=data_root,
            records=_iter_synthetic_smoke_records(dom, 60),
            shard_tokens=4000,
            val_tokens=600,
            min_val_docs=3,
        )
    return tok_dir, data_root


def _write_mix(tmp_path: Path) -> Path:
    w = "{ papers = 0.4, chemistry = 0.3, proteins = 0.2, dna = 0.1 }"
    mix = tmp_path / "mix.toml"
    mix.write_text(
        f'[stages.s1]\ntarget_tokens = 1\nweights = {w}\n[stages.s3]\ntarget_tokens = 1\nweights = {w}\n'
    )
    return mix


def _run_train(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> None:
    monkeypatch.setattr(sys, "argv", ["femtoscience.train", *argv])
    train_mod.main()


def test_two_stage_train_convert_and_reload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(0)
    tok_dir, data_root = _build_tiny_corpus(tmp_path)
    mix = _write_mix(tmp_path)
    common = [
        "--model-config", str(ROOT / "configs" / "models.toml"),
        "--model-preset", "smoke",
        "--data-config", str(mix),
        "--data-root", str(data_root),
        "--tokenizer", str(tok_dir),
        "--batch-size", "2",
        "--lr", "3e-3",
        "--muon-lr", "6e-3",
        "--eval-batches", "1",
        "--log-interval", "1",
        "--no-grouped-mm",
    ]  # fmt: skip
    s1 = tmp_path / "runs" / "s1"
    _run_train(
        monkeypatch,
        [*common, "--stage", "s1", "--run-dir", str(s1), "--seq-len", "64", "--max-steps", "6",
         "--warmup-steps", "2", "--decay-steps", "0", "--eval-interval", "3", "--save-interval", "6"],
    )  # fmt: skip
    s1_ckpt = s1 / "step_0000006.pt"
    assert s1_ckpt.exists()

    # "Cooldown": longer context (RoPE tables are extended on the fly), doc mask, frozen MoE bias,
    # 1_minus_sqrt decay to 0, initialised from stage 1 with the step counter reset.
    s3 = tmp_path / "runs" / "s3"
    _run_train(
        monkeypatch,
        [*common, "--stage", "s3", "--run-dir", str(s3), "--seq-len", "128", "--doc-mask",
         "--moe-bias-lr", "0.0", "--init-from", str(s1_ckpt), "--resume", "auto", "--reset-step",
         "--max-steps", "4", "--warmup-steps", "0", "--decay-steps", "4", "--decay-type", "1_minus_sqrt",
         "--eval-interval", "4", "--save-interval", "4"],
    )  # fmt: skip
    s3_ckpt = s3 / "step_0000004.pt"
    assert s3_ckpt.exists()
    recs = [json.loads(line) for line in (s3 / "metrics.jsonl").read_text().splitlines()]
    train_recs = [r for r in recs if "loss" in r]
    assert train_recs[-1]["lr"] == pytest.approx(3e-3 * (1 - (3 / 4) ** 0.5))
    assert any("eval" in r for r in recs)

    ckpt = torch.load(s3_ckpt, map_location="cpu", weights_only=False)
    assert ckpt["model_cfg"]["seq_len"] == 128 and ckpt["model_cfg"]["moe_bias_lr"] == 0.0
    assert "optimizer" in ckpt

    out = tmp_path / "release" / "stage3"
    report = convert_checkpoint(s3_ckpt, tok_dir, out, stage="stage3_cooldown", cumulative_tokens=1e3, world_size=1)
    assert report["verified"] and report["native_roundtrip_max_logit_diff"] < 1e-4
    for name in (
        "model.safetensors",
        "mtp.safetensors",
        "config.json",
        "modeling_femtoscience.py",
        "configuration_femtoscience.py",
        "tokenization_femtoscience.py",
        "tokenizer.json",
        "tokenizer_config.json",
        "training_metadata.json",
        "checksums.sha256",
    ):
        assert (out / name).exists(), name
    assert not (out / "__pycache__").exists()
    meta = json.loads((out / "training_metadata.json").read_text())
    assert meta["step"] == 4 and meta["context_length"] == 128 and meta["tokens_per_step"] == 2 * 128
    assert "data_root" not in meta["train_args"] and "run_dir" not in meta["train_args"]
    assert str(tmp_path) not in (out / "training_metadata.json").read_text()
    assert str(tmp_path) not in (out / "config.json").read_text()

    from safetensors import safe_open

    with safe_open(str(out / "model.safetensors"), "pt") as f:
        keys = list(f.keys())
        assert not any(k.startswith("mtp.") for k in keys)
        dtypes = {f.get_tensor(k).dtype for k in keys if "e_bias" not in k}
        assert dtypes == {torch.bfloat16}

    # Reload (trunk + MTP) and compare against the original weights cast to bf16.
    model, _ = load_pretrained(out, "cpu")
    assert model.mtp is not None
    ref = FemtoScienceMoE(ModelConfig(**{**ckpt["model_cfg"], "use_grouped_mm": False}))
    trunk, mtp = split_state_dict(ckpt["model"])
    ref.load_state_dict({**trunk, **mtp})
    x = torch.randint(0, model.cfg.vocab_size, (2, 40))
    with torch.no_grad():
        a = model.float()(x)["logits"]
        b = ref.float()(x)["logits"]
    assert torch.allclose(a, b, atol=1e-5)

    # The .pt path of load_pretrained gives the same model too.
    model_pt, meta_pt = load_pretrained(s3_ckpt, "cpu")
    assert meta_pt["step"] == 4 and "optimizer" not in meta_pt
    for k, v in model_pt.state_dict().items():
        assert torch.equal(v, ckpt["model"][k]), k

    # Greedy generation runs from the release dir.
    from femtoscience.infer import generate_cached

    tok = FemtoScienceTokenizer.load(out)
    prompt = tok.encode("Protein [START_AMINO]MKT", add_bos=False)
    gen = generate_cached(model.eval(), [prompt], max_new_tokens=5, temperature=0.0, device="cpu")
    assert len(gen) == 1 and 1 <= len(gen[0]) <= 5


def test_transformers_remote_code_matches_native(tmp_path: Path) -> None:
    transformers = pytest.importorskip("transformers")
    import dataclasses

    tok = FemtoScienceTokenizer.train(
        ["Aspirin [START_SMILES]CC(=O)Oc1ccccc1C(=O)O[END_SMILES] is an analgesic.", "[START_DNA]ATGC[END_DNA]"] * 4,
        vocab_size=2048,
        mode="modality_aware",
        min_frequency=1,
    )
    tok.save(tmp_path / "tok")
    torch.manual_seed(3)
    cfg = ModelConfig.from_toml(ROOT / "configs" / "models.toml", "smoke", vocab_size=tok.vocab_size, use_grouped_mm=False)
    model = FemtoScienceMoE(cfg)
    with torch.no_grad():  # trained-like, near-tied routing biases
        for name, buf in model.named_buffers():
            if name.endswith("e_bias"):
                buf.copy_(5.0 + 0.01 * torch.randn_like(buf))
    torch.save(
        {"step": 1, "model_cfg": dataclasses.asdict(cfg), "model": model.state_dict(), "optimizer": {}, "args": {}},
        tmp_path / "c.pt",
    )
    out = tmp_path / "out"
    convert_checkpoint(tmp_path / "c.pt", tmp_path / "tok", out)

    hf_tok = transformers.AutoTokenizer.from_pretrained(out, trust_remote_code=True)
    hf = transformers.AutoModelForCausalLM.from_pretrained(out, trust_remote_code=True, dtype=torch.float32).eval()
    assert hf.config.num_experts_per_tok == cfg.top_k and hf.config.n_experts == cfg.n_experts
    assert hf.config.num_hidden_layers == cfg.n_layers and hf.config.hidden_size == cfg.d_model
    # transformers reserves `top_k`/`use_mtp` for generation; neither may leak into the generation config
    gen_diff = transformers.GenerationConfig.from_model_config(hf.config).to_diff_dict()
    assert "top_k" not in gen_diff and "use_mtp" not in gen_diff
    native, _ = load_pretrained(out, "cpu", load_mtp=False)
    assert native.cfg.top_k == cfg.top_k

    # bundles exported before the rename (config.json with `top_k` / `use_mtp`) still load both ways
    old = tmp_path / "old_bundle"
    shutil.copytree(out, old)
    raw = json.loads((old / "config.json").read_text())
    raw["top_k"] = raw.pop("num_experts_per_tok")
    raw["use_mtp"] = raw.pop("mtp_head")
    (old / "config.json").write_text(json.dumps(raw))
    hf_old = transformers.AutoModelForCausalLM.from_pretrained(old, trust_remote_code=True, dtype=torch.float32)
    assert hf_old.config.num_experts_per_tok == cfg.top_k
    assert load_pretrained(old, "cpu", load_mtp=False)[0].cfg.top_k == cfg.top_k
    text = "Aspirin [START_SMILES]CC(=O)O[END_SMILES] and [START_DNA]ATGC[END_DNA]"
    assert hf_tok.encode(text) == tok.encode(text, add_bos=False)
    x = torch.tensor([hf_tok.encode(text)])
    with torch.no_grad():
        a = hf(x).logits
        b = native.float().eval()(x)["logits"]
    assert torch.allclose(a, b, atol=1e-4)

    # the README / model card snippet: standard tokenizer call + model.generate()
    enc = hf_tok(text, return_tensors="pt")
    assert enc["input_ids"].tolist() == x.tolist()
    with torch.no_grad():
        gen = hf.generate(**enc, max_new_tokens=5, do_sample=False)
    assert gen.shape[1] > x.shape[1] and isinstance(hf_tok.decode(gen[0]), str)

    hf_bf16 = transformers.AutoModelForCausalLM.from_pretrained(out, trust_remote_code=True, dtype=torch.bfloat16)
    biases = [b for n, b in hf_bf16.named_buffers() if n.endswith("e_bias")]
    assert biases and all(b.dtype == torch.float32 for b in biases)
    assert hf_bf16.lm_head.weight.dtype == torch.bfloat16

    from femtoscience.hub import cast_for_inference

    native_bf16 = cast_for_inference(native, torch.bfloat16)
    assert all(b.dtype == torch.float32 for n, b in native_bf16.named_buffers() if n.endswith("e_bias"))
    with torch.no_grad():
        assert torch.isfinite(hf_bf16(x).logits).all()
