"""HF remote-code export parity (standalone modeling/tokenization files)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

from femtoscience.export_hf import _import_local_module, export_hf_model
from femtoscience.model import FemtoScienceMoE, ModelConfig
from femtoscience.tokenizer import FemtoScienceTokenizer

ROOT = Path(__file__).resolve().parents[1]


def _make_tok() -> FemtoScienceTokenizer:
    docs = [
        "Aspirin [START_SMILES]CC(=O)Oc1ccccc1C(=O)O[END_SMILES] has molecular weight 180.16 g/mol.",
        "Water [START_SELFIES][O][END_SELFIES] and ethanol [START_SMILES]CCO[END_SMILES] are solvents.",
        "Protein [START_AMINO]MKTVRQERLKSIV[END_AMINO] DNA [START_DNA]ATGCGATACGCT[END_DNA].",
        "Let us solve the math integral carefully and verify with python assert tests.",
    ]
    return FemtoScienceTokenizer.train(docs, vocab_size=1024, mode="modality_aware", min_frequency=1)


def _make_model(vocab_size: int, *, use_mtp: bool = True, seed: int = 19) -> FemtoScienceMoE:
    torch.manual_seed(seed)
    cfg = ModelConfig.from_toml(
        ROOT / "configs" / "models.toml",
        "smoke",
        vocab_size=vocab_size,
        use_mtp=use_mtp,
        seq_len=128,
        moe_bias_lr=0.0,
        seq_aux_alpha=0.0,
    )
    return FemtoScienceMoE(cfg)



def test_export_hf_standalone_parity(tmp_path: Path) -> None:
    tok = _make_tok()
    tok_dir = tmp_path / "tok"
    tok.save(tok_dir)

    model = _make_model(tok.vocab_size, use_mtp=True, seed=55)
    ckpt_path = tmp_path / "ckpt.pt"
    import dataclasses

    torch.save(
        {
            "step": 42,
            "model_cfg": dataclasses.asdict(model.cfg),
            "model": model.state_dict(),
        },
        ckpt_path,
    )

    hf_dir = tmp_path / "hf_export"
    report = export_hf_model(ckpt_path, tok_dir, hf_dir, dtype="fp32", keep_mtp=False, verify=True)
    assert report["verified"] is True
    assert report["max_logit_diff"] < 1e-5
    for fname in ("config.json", "configuration_femtoscience.py", "modeling_femtoscience.py", "tokenization_femtoscience.py", "tokenizer.json", "tokenizer_config.json", "generation_config.json"):
        assert (hf_dir / fname).exists()

    # Also verify standalone KV-cache incremental decoding + apply_chat_template + SELFIES roundtrip
    pkg_name = "_femtoscience_hf_test_pkg"
    pkg = type(sys)("pkg")
    pkg.__path__ = [str(hf_dir)]  # type: ignore[attr-defined]
    sys.modules[pkg_name] = pkg
    cfg_mod = _import_local_module(f"{pkg_name}.configuration_femtoscience", hf_dir / "configuration_femtoscience.py")
    tok_mod = _import_local_module(f"{pkg_name}.tokenization_femtoscience", hf_dir / "tokenization_femtoscience.py")
    mdl_mod = _import_local_module(f"{pkg_name}.modeling_femtoscience", hf_dir / "modeling_femtoscience.py")

    hf_tok = tok_mod.FemtoScienceHFTokenizer.from_pretrained(hf_dir)
    selfies_text = "Ethanol [START_SELFIES][C][C][O][END_SELFIES] in water."
    assert hf_tok.encode(selfies_text) == tok.encode(selfies_text, add_bos=False)
    assert hf_tok.decode(hf_tok.encode(selfies_text)) == selfies_text
    chat_ids = hf_tok.apply_chat_template(
        [{"role": "user", "content": "Hi"}], add_generation_prompt=True, tokenize=True
    )
    assert isinstance(chat_ids, list) and len(chat_ids) > 2

    import json

    cfg_raw = json.loads((hf_dir / "config.json").read_text())
    hf_cfg = cfg_mod.FemtoScienceConfig(
        **{k: v for k, v in cfg_raw.items() if k not in {"architectures", "auto_map", "model_type", "torch_dtype"}}
    )
    hf_model = mdl_mod.FemtoScienceMoEForCausalLM(hf_cfg)
    weight_file = hf_dir / report["weight_file"]
    if report["weight_file"] == "model.safetensors":
        from safetensors.torch import load_file

        sd = load_file(str(weight_file))
    else:
        sd = torch.load(weight_file, map_location="cpu", weights_only=True)
    hf_model.load_state_dict(sd, strict=True)
    hf_model.eval()

    x = torch.randint(4, tok.vocab_size, (1, 10))
    field = mdl_mod._CACHE_FIELD
    with torch.no_grad():
        full_logits = hf_model(x).logits
        out_prefill = hf_model(x[:, :-1], use_cache=True)
        out_step = hf_model(x[:, -1:], **{field: getattr(out_prefill, field)}, use_cache=True)
        # the pre-5.x kwarg name keeps working
        out_prefill2 = hf_model(x[:, :-1], use_cache=True)
        out_step2 = hf_model(x[:, -1:], past_key_values=getattr(out_prefill2, field), use_cache=True)
    assert torch.allclose(full_logits[:, -1:, :], out_step.logits, atol=1e-5)
    assert torch.allclose(full_logits[:, -1:, :], out_step2.logits, atol=1e-5)
    assert getattr(out_step, field).get_seq_length() == 10

    if hasattr(hf_model, "generate"):  # transformers installed: GenerationMixin is wired up
        _check_generate(hf_model, tok)


def _greedy_by_recompute(model, ids: torch.Tensor, n: int, eos_id: int) -> list[int]:
    out: list[int] = []
    with torch.no_grad():
        for _ in range(n):
            nxt = int(model(ids).logits[0, -1].argmax())
            out.append(nxt)
            if nxt == eos_id:
                break
            ids = torch.cat([ids, torch.tensor([[nxt]])], dim=1)
    return out


def _check_generate(hf_model, tok) -> None:
    """model.generate() (KV cache) matches greedy decoding by full recompute, also left-padded in a batch."""
    torch.manual_seed(3)
    a = torch.randint(4, tok.vocab_size, (1, 7))
    b = torch.randint(4, tok.vocab_size, (1, 4))
    kw = {"max_new_tokens": 8, "do_sample": False, "eos_token_id": tok.eos_id, "pad_token_id": tok.pad_id}
    with torch.no_grad():
        gen_a = hf_model.generate(a, attention_mask=torch.ones_like(a), **kw)[0, a.shape[1]:].tolist()
    ref_a = _greedy_by_recompute(hf_model, a, 8, tok.eos_id)
    assert gen_a[: len(ref_a)] == ref_a

    pad = a.shape[1] - b.shape[1]
    batch = torch.cat([a, torch.cat([torch.full((1, pad), tok.pad_id), b], dim=1)])
    mask = torch.cat([torch.ones_like(a), torch.cat([torch.zeros(1, pad, dtype=torch.long), torch.ones_like(b)], dim=1)])
    with torch.no_grad():
        gen = hf_model.generate(batch, attention_mask=mask, **kw)[:, a.shape[1]:].tolist()
    ref_b = _greedy_by_recompute(hf_model, b, 8, tok.eos_id)
    assert gen[0][: len(ref_a)] == ref_a
    assert gen[1][: len(ref_b)] == ref_b




def test_hf_tokenizer_from_hub_repo_id(tmp_path: Path, monkeypatch) -> None:
    """A Hub repo id (not a local folder) must be resolved through huggingface_hub, with revision passed on."""
    import huggingface_hub

    from femtoscience.export_hf import _render_tokenization_py

    tok = _make_tok()
    snap = tmp_path / "snapshot"
    tok.save(snap)
    mod_path = tmp_path / "tokenization_femtoscience.py"
    mod_path.write_text(_render_tokenization_py())
    tok_mod = _import_local_module("_femtoscience_hub_tok_test", mod_path)

    calls = []

    def fake_snapshot_download(repo_id, **kw):
        calls.append((repo_id, kw))
        return str(snap)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    monkeypatch.chdir(tmp_path)
    hf_tok = tok_mod.FemtoScienceHFTokenizer.from_pretrained("someone/SomeRepo", revision="stage1-185B")
    assert calls and calls[0][0] == "someone/SomeRepo" and calls[0][1]["revision"] == "stage1-185B"
    text = "Protein [START_AMINO]MKTV[END_AMINO]"
    assert hf_tok.encode(text) == tok.encode(text, add_bos=False)
