"""High-signal unit tests for FemtoScience tokenizer, MoE architecture, Muon 3D experts, shards, and cluv."""

from __future__ import annotations

from pathlib import Path

import torch

from femtoscience.data.loader import (
    DomainShardSplit,
    MultiDomainDataLoader,
    PrefetchingMultiDomainLoader,
    compute_position_ids,
    iter_val_batches,
)
from femtoscience.data.prepare import _iter_synthetic_smoke_records, prepare_domain_shards
from femtoscience.formatters import (
    format_agentic_trace,
    format_chemistry,
    format_dna_chunks,
    format_protein,
    format_record,
)
from femtoscience.model import FemtoScienceMoE, ModelConfig, chunked_linear_cross_entropy
from femtoscience.optim import build_optimizer, newton_schulz_orthogonalize, wsd_lr_multiplier
from femtoscience.tokenizer import FemtoScienceTokenizer

ROOT = Path(__file__).resolve().parents[1]


def _train_tiny_tokenizer(mode: str = "modality_aware", vocab_size: int = 1024) -> FemtoScienceTokenizer:
    docs: list[str] = []
    for dom in ("papers", "chemistry", "proteins", "dna", "code", "agentic"):
        for rec in _iter_synthetic_smoke_records(dom, 15):
            if "messages" in rec:
                txt = format_agentic_trace(rec["messages"])
            elif "smiles" in rec:
                txt = format_chemistry(smiles=rec["smiles"], selfies=rec["selfies"], text=rec["text"])
            elif "sequence" in rec and dom == "proteins":
                txt = format_protein(rec["sequence"], name=rec["name"], organism=rec["organism"], function=rec["function"])
            elif "sequence" in rec and dom == "dna":
                txt = format_dna_chunks(rec["sequence"], metadata=rec["description"])[0]
            else:
                txt = str(rec.get("body") or rec.get("code") or "")
            if txt:
                docs.append(txt)
    return FemtoScienceTokenizer.train(docs, vocab_size=vocab_size, mode=mode, min_frequency=1)


def test_tokenizer_modality_roundtrip(tmp_path: Path) -> None:
    tok = _train_tiny_tokenizer(mode="modality_aware", vocab_size=1024)
    assert tok.vocab_size == 1024

    samples = [
        "In 2026, E = -12.345 eV [START_REF]Vaswani2017[END_REF].",
        "[START_SMILES]CC(=O)Oc1ccccc1C(=O)O[END_SMILES] + [START_SMILES]C1=CC=C(C=C1)Cl[END_SMILES] %10 [nH] [Na+]",
        "[START_SELFIES][C][=C][Branch1][C][O][Ring1][#Branch1][END_SELFIES]",
        "[START_AMINO]MKTVRQERL*[END_AMINO]",
        "[START_DNA]ACGTUN[END_DNA]",
        '<|im_start|>assistant\n<|think|>plan 123<|/think|><|tool_call|>{"x":1}<|/tool_call|><|tool_response|>42<|/tool_response|>Done.<|im_end|>',
    ]
    for s in samples:
        ids = tok.encode(s)
        assert tok.decode(ids, skip_special_tokens=False) == s

    # Verify atomic 1-residue / 1-base tokenization inside bio spans
    aa_ids = tok.encode("[START_AMINO]MKTVRQERL*[END_AMINO]")
    assert len(aa_ids) == 10 + 2
    assert tok.decode(aa_ids, skip_special_tokens=True) == "MKTVRQERL*"

    dna_ids = tok.encode("[START_DNA]ACGTUN[END_DNA]")
    assert len(dna_ids) == 6 + 2
    assert tok.decode(dna_ids, skip_special_tokens=True) == "ACGTUN"

    # Verify save/load and plain_bpe ablation mode
    save_dir = tok.save(tmp_path / "tok")
    reloaded = FemtoScienceTokenizer.load(save_dir)
    assert reloaded.content_hash() == tok.content_hash()
    assert reloaded.decode(reloaded.encode(samples[1])) == samples[1]

    plain = _train_tiny_tokenizer(mode="plain_bpe", vocab_size=1024)
    assert plain.vocab_size == 1024
    assert plain.decode(plain.encode(samples[1])) == samples[1]


def test_moe_forward_backward_and_bias_update() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig.from_toml(ROOT / "configs" / "models.toml", "smoke")
    model = FemtoScienceMoE(cfg)

    actual_params = sum(p.numel() for p in model.parameters())
    counts = cfg.param_counts()
    assert actual_params == counts["total"], f"Mismatch: actual={actual_params} vs expected={counts['total']}"

    x = torch.randint(0, cfg.vocab_size, (2, 16))
    y = torch.randint(0, cfg.vocab_size, (2, 16))
    pos_ids = compute_position_ids(x, eos_id=1)

    out = model(x, targets=y, position_ids=pos_ids, eos_id=1)
    assert torch.isfinite(out["loss"])
    assert torch.isfinite(out["ce_loss"])
    assert torch.isfinite(out["mtp_loss"])
    out["loss"].backward()

    checked = {"tok_emb.weight": False, "lm_head.weight": False, "router.weight": False, "w1": False, "gate_proj": False, "mtp": False}
    for name, p in model.named_parameters():
        assert p.grad is not None, f"Missing grad for {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name}"
        assert p.grad.abs().sum() > 0, f"Zero grad for {name}"
        for key in list(checked.keys()):
            if key in name:
                checked[key] = True
    assert all(checked.values()), f"Unchecked components: {checked}"

    # Verify aux-loss-free bias update pushes overloaded experts down and underloaded up
    moe = model.blocks[1].ffn
    moe.expert_load_accum.zero_()
    moe.expert_load_accum[0] = 100.0
    moe.expert_load_accum[1:] = 0.0
    stats = model.update_moe_biases()
    assert stats["moe_max_vio"] > 0
    assert moe.e_bias[0] < 0 and (moe.e_bias[1:] > 0).all()
    assert moe.expert_load_accum.sum() == 0


def test_muon_3d_expert_orthogonalization() -> None:
    torch.manual_seed(1)
    g2 = torch.randn(32, 64)
    o2 = newton_schulz_orthogonalize(g2)
    gram2 = o2 @ o2.mT
    # 5-step quintic Newton-Schulz drives singular values near 1 (diagonal ~ 1, off-diag small)
    assert torch.diag(gram2).mean().item() > 0.6
    off_diag2 = gram2 - torch.diag(torch.diag(gram2))
    assert off_diag2.abs().mean().item() < 0.15

    # Batched 3D experts (both tall and wide)
    g3_wide = torch.randn(8, 32, 64)
    o3_wide = newton_schulz_orthogonalize(g3_wide)
    assert o3_wide.shape == g3_wide.shape
    gram3 = o3_wide @ o3_wide.mT
    assert gram3[:, range(32), range(32)].mean().item() > 0.6

    g3_tall = torch.randn(8, 64, 32)
    o3_tall = newton_schulz_orthogonalize(g3_tall)
    assert o3_tall.shape == g3_tall.shape
    assert torch.isfinite(o3_tall).all()

    cfg = ModelConfig.from_toml(ROOT / "configs" / "models.toml", "smoke")
    model = FemtoScienceMoE(cfg)
    opt = build_optimizer(model, lr=1e-3, muon_lr=2e-3, optimizer_type="muon_adamw")

    muon_set = {id(p) for g in opt.param_groups if g["use_muon"] for p in g["params"]}
    assert id(model.blocks[1].ffn.w1) in muon_set
    assert id(model.blocks[0].attn.q_proj.weight) in muon_set
    assert id(model.tok_emb.weight) not in muon_set
    assert id(model.lm_head.weight) not in muon_set
    assert id(model.blocks[1].ffn.router.weight) not in muon_set

    x = torch.randint(0, cfg.vocab_size, (2, 12))
    y = torch.randint(0, cfg.vocab_size, (2, 12))
    loss = model(x, targets=y)["loss"]
    loss.backward()
    before = model.blocks[1].ffn.w1.detach().clone()
    opt.step()
    assert not torch.equal(before, model.blocks[1].ffn.w1)
    assert torch.isfinite(model.blocks[1].ffn.w1).all()
    assert wsd_lr_multiplier(0, warmup_steps=10, stable_steps=20, decay_steps=10) == 0.1
    assert wsd_lr_multiplier(15, warmup_steps=10, stable_steps=20, decay_steps=10) == 1.0
    assert wsd_lr_multiplier(40, warmup_steps=10, stable_steps=20, decay_steps=10) == 0.0


def test_shard_roundtrip_and_position_reset(tmp_path: Path) -> None:
    tok = _train_tiny_tokenizer(mode="modality_aware", vocab_size=1024)
    data_root = tmp_path / "shards"
    for dom in ("papers", "chemistry"):
        manifest = prepare_domain_shards(
            domain=dom,
            tokenizer=tok,
            out_dir=data_root,
            records=_iter_synthetic_smoke_records(dom, 20),
            shard_tokens=200,
            val_tokens=150,
            min_val_docs=3,
        )
        assert manifest["train_tokens"] > 0
        assert manifest["val_tokens"] > 0

    pos = compute_position_ids(torch.tensor([[10, 11, 1, 20, 21, 1, 30]]), eos_id=1)
    assert pos.tolist() == [[0, 1, 2, 0, 1, 2, 0]]

    weights = {"papers": 0.6, "chemistry": 0.4}
    loader_a = MultiDomainDataLoader(data_root, weights, batch_size=2, seq_len=16, seed=7)
    loader_b = MultiDomainDataLoader(data_root, weights, batch_size=2, seq_len=16, seed=7)
    xa, ya, pa = loader_a.get_batch(step=3)
    xb, yb, pb = loader_b.get_batch(step=3)
    assert torch.equal(xa, xb) and torch.equal(ya, yb) and torch.equal(pa, pb)

    val_split = DomainShardSplit(data_root / "papers", split="val")
    val_batches = iter_val_batches(val_split, batch_size=2, seq_len=16, max_batches=4)
    assert len(val_batches) >= 1


def test_real_dataset_schema_formatters() -> None:
    # Jupyter cells/types schema (codeparrot/github-jupyter-parsed)
    jup = format_record({"cells": ["# Title", "x = 1 + 2"], "types": ["markdown", "code"], "path": "a.ipynb"}, "code")
    assert len(jup) == 1 and "# %% [markdown]" in jup[0] and "x = 1 + 2" in jup[0]

    # JSON-string messages schema (Agent-Ark/Toucan-1.5M) + <think> normalization
    toucan = format_record({"messages": '[{"role":"user","content":"Hi"},{"role":"assistant","content":"<think>a</think>ok"}]'}, "agentic")
    assert len(toucan) == 1 and "<|think|>a<|/think|>" in toucan[0] and "<|im_start|>assistant" in toucan[0]

    # Legacy raw-mirror tag rewrite
    legacy = format_record(
        {"text": "<|user_start|>2+2?<|user_end|><|assistant_start|><|tool_start|>python\nprint(4)<|tool_end|><|output_start|>4<|output_end|>4<|assistant_end|>"},
        "math",
    )
    assert len(legacy) == 1 and "<|im_start|>user" in legacy[0] and "<|tool_call|>python" in legacy[0] and "<|tool_response|>4<|/tool_response|>" in legacy[0]

    # chempile-lift inline SMILES, chempile-instruction (input/output), and uniref50 protein metadata
    lift = format_record({"text": "The compound with the SMILES of CCO has low toxicity."}, "chemistry")
    assert len(lift) == 1 and "[START_SMILES]CCO[END_SMILES]" in lift[0]
    chem = format_record({"input": "Predict boiling point of ethanol", "output": "78.37 C"}, "chemistry")
    assert len(chem) == 1 and "<|im_start|>assistant" in chem[0]
    chem_empty_out = format_record({"text": "Full stackexchange Q&A reasoning text here.", "input": "Full", "output": ""}, "chemistry")
    assert len(chem_empty_out) == 1 and "Full stackexchange Q&A" in chem_empty_out[0]
    prot = format_record({"sequence": "MKTVRQERLKSIV", "rep_protein_name": "Kinase", "common_taxon": "E. coli", "go_mf": ["ATP binding"]}, "proteins")
    assert len(prot) == 1 and "[START_AMINO]MKTVRQERLKSIV[END_AMINO]" in prot[0] and "ATP binding" in prot[0]
    prot_nested = format_record(
        {
            "sequence": "MKTVRQERLKSIV",
            "uniprot_id": "P12345",
            "organism": {"name": "E. coli", "taxon_id": 562},
            "functional_annotation": {"uniprot_function_description": "Bile acid oxidation"},
            "interpro_entries": [{"interpro_id": "IPR001", "name": "NAD binding"}],
            "catalytic_mechanism": {"mcsa_enzyme_name": "", "mcsa_description": ""},
        },
        "proteins",
    )
    assert len(prot_nested) == 1 and "Organism: E. coli" in prot_nested[0] and "NAD binding" in prot_nested[0] and "Bile acid oxidation" in prot_nested[0]
    assert format_record({"sequence": "MKTVRQERLKSIV", "split": "test", "functional_annotation": "Kinase"}, "proteins") == []

    ocr = format_record({"input": "Write quicksort", "output": "<think>plan</think>\ndef qs(): pass"}, "agentic")
    assert len(ocr) == 1 and "<|im_start|>user" in ocr[0] and "<|im_start|>assistant" in ocr[0] and "<|think|>plan<|/think|>" in ocr[0]


def test_tokenizer_encode_batch_matches_encode() -> None:
    docs = [
        "",
        "Quantum electrodynamics predicts alpha^-1 ~ 137.",
        "[START_SMILES]CC(=O)Oc1ccccc1[END_SMILES]",
        "[START_SELFIES][C][=C][O][END_SELFIES]",
        "[START_AMINO]MKTVRQERL*[END_AMINO]",
        "[START_DNA]ACGTUN[END_DNA]",
        "<|im_start|>assistant\n<|think|>solve<|/think|>42<|im_end|>",
    ]
    for mode in ("modality_aware", "plain_bpe"):
        tok = _train_tiny_tokenizer(mode=mode, vocab_size=1024)
        for add_bos, add_eos in ((False, False), (True, True)):
            batched = tok.encode_batch(docs, add_bos=add_bos, add_eos=add_eos)
            single = [tok.encode(d, add_bos=add_bos, add_eos=add_eos) for d in docs]
            assert batched == single


def test_three_stage_250b_wsd_schedule() -> None:
    # Exact 3-stage 250B schedule @ 1,048,576 tok/step: Stage1=176,429, Stage2=219,344, Stage3=238,418
    warm, stable, decay = 2000, 217344, 19074
    assert abs(wsd_lr_multiplier(0, warmup_steps=warm, stable_steps=stable, decay_steps=decay) - 1.0 / warm) < 1e-12
    assert wsd_lr_multiplier(1999, warmup_steps=warm, stable_steps=stable, decay_steps=decay) == 1.0
    assert wsd_lr_multiplier(176429, warmup_steps=warm, stable_steps=stable, decay_steps=decay) == 1.0
    assert wsd_lr_multiplier(219343, warmup_steps=warm, stable_steps=stable, decay_steps=decay) == 1.0
    assert wsd_lr_multiplier(219344, warmup_steps=warm, stable_steps=stable, decay_steps=decay) == 1.0
    mid = wsd_lr_multiplier(228881, warmup_steps=warm, stable_steps=stable, decay_steps=decay)
    assert 0.0 < mid < 1.0
    assert wsd_lr_multiplier(238418, warmup_steps=warm, stable_steps=stable, decay_steps=decay) == 0.0


def test_chunked_linear_cross_entropy_parity() -> None:
    torch.manual_seed(7)
    x_ref = torch.randn(37, 24, requires_grad=True)
    w_ref = torch.randn(53, 24, requires_grad=True)
    x_chk = x_ref.detach().clone().requires_grad_(True)
    w_chk = w_ref.detach().clone().requires_grad_(True)
    targets = torch.randint(0, 53, (37,))
    targets[0] = -100
    targets[13] = -100
    targets[-1] = -100

    loss_ref = torch.nn.functional.cross_entropy(torch.nn.functional.linear(x_ref, w_ref), targets, ignore_index=-100)
    loss_chk = chunked_linear_cross_entropy(x_chk, w_chk, targets, ignore_index=-100, chunk_size=12)
    loss_ref.backward()
    loss_chk.backward()

    assert torch.allclose(loss_ref, loss_chk, atol=1e-6, rtol=1e-5)
    assert torch.allclose(x_ref.grad, x_chk.grad, atol=1e-6, rtol=1e-5)
    assert torch.allclose(w_ref.grad, w_chk.grad, atol=1e-6, rtol=1e-5)

    # All-ignored edge case
    x_ign = x_ref.detach().clone().requires_grad_(True)
    w_ign = w_ref.detach().clone().requires_grad_(True)
    loss_ign = chunked_linear_cross_entropy(x_ign, w_ign, torch.full((37,), -100, dtype=torch.long), chunk_size=12)
    loss_ign.backward()
    assert loss_ign.item() == 0.0
    assert torch.count_nonzero(x_ign.grad) == 0 and torch.count_nonzero(w_ign.grad) == 0


def test_vectorized_moe_bias_update_parity() -> None:
    import copy

    torch.manual_seed(11)
    cfg = ModelConfig.from_toml(ROOT / "configs" / "models.toml", "smoke", n_layers=3)
    m_vec = FemtoScienceMoE(cfg)
    m_ref = copy.deepcopy(m_vec)
    m_no_stats = copy.deepcopy(m_vec)

    loads = [
        torch.tensor([10.0, 0.0, 5.0, 1.0, 3.0, 7.0, 2.0, 4.0]),
        torch.tensor([2.0, 4.0, 8.0, 6.0, 1.0, 0.0, 5.0, 6.0]),
    ]
    for idx, blk in enumerate([b for b in m_vec.blocks if b.is_moe]):
        blk.ffn.expert_load_accum.copy_(loads[idx])
        [b for b in m_ref.blocks if b.is_moe][idx].ffn.expert_load_accum.copy_(loads[idx])
        [b for b in m_no_stats.blocks if b.is_moe][idx].ffn.expert_load_accum.copy_(loads[idx])

    vec_stats = m_vec.update_moe_biases(return_stats=True)
    no_stats = m_no_stats.update_moe_biases(return_stats=False)
    assert no_stats == {}

    ref_vios, ref_mins, ref_maxs, ref_biases = [], [], [], []
    for blk in m_ref.blocks:
        if blk.is_moe:
            s = blk.ffn.update_bias(cfg.moe_bias_lr)
            ref_vios.append(s["max_vio"])
            ref_mins.append(s["min_frac"])
            ref_maxs.append(s["max_frac"])
            ref_biases.append(float(blk.ffn.e_bias.abs().mean().item()))
    assert abs(vec_stats["moe_max_vio"] - max(ref_vios)) < 1e-6
    assert abs(vec_stats["moe_min_frac"] - min(ref_mins)) < 1e-6
    assert abs(vec_stats["moe_max_frac"] - max(ref_maxs)) < 1e-6
    assert abs(vec_stats["moe_bias_abs"] - sum(ref_biases) / len(ref_biases)) < 1e-6

    for b1, b2, b3 in zip(m_vec.blocks, m_ref.blocks, m_no_stats.blocks):
        if b1.is_moe:
            assert torch.allclose(b1.ffn.e_bias, b2.ffn.e_bias)
            assert torch.allclose(b3.ffn.e_bias, b2.ffn.e_bias)
            assert torch.count_nonzero(b3.ffn.expert_load_accum) == 0


def test_legacy_int_step_checkpoint_resume_parity() -> None:
    import copy

    torch.manual_seed(3)
    cfg = ModelConfig.from_toml(ROOT / "configs" / "models.toml", "smoke")
    m_base = FemtoScienceMoE(cfg)
    opt_base = build_optimizer(m_base, lr=5e-4, muon_lr=1e-3, weight_decay=0.1, optimizer_type="muon_adamw")

    for _ in range(2):
        x = torch.randint(0, cfg.vocab_size, (2, 12))
        y = torch.randint(0, cfg.vocab_size, (2, 12))
        opt_base.zero_grad()
        m_base(x, targets=y)["loss"].backward()
        opt_base.step()

    # Simulate legacy checkpoint where AdamW state["step"] is saved as Python int
    legacy_sd = copy.deepcopy(opt_base.state_dict())
    for st in legacy_sd["state"].values():
        if "step" in st:
            st["step"] = int(st["step"].item()) if isinstance(st["step"], torch.Tensor) else int(st["step"])

    m_resumed = copy.deepcopy(m_base)
    opt_resumed = build_optimizer(m_resumed, lr=5e-4, muon_lr=1e-3, weight_decay=0.1, optimizer_type="muon_adamw")
    opt_resumed.load_state_dict(legacy_sd)

    m_ref = copy.deepcopy(m_base)
    ref_states = {p: copy.deepcopy(opt_base.state[p_old]) for p_old, p in zip(m_base.parameters(), m_ref.parameters())}

    x = torch.randint(0, cfg.vocab_size, (2, 12))
    y = torch.randint(0, cfg.vocab_size, (2, 12))
    opt_resumed.zero_grad()
    m_resumed(x, targets=y)["loss"].backward()
    opt_resumed.step()

    m_ref.zero_grad()
    m_ref(x, targets=y)["loss"].backward()
    with torch.no_grad():
        for name, p_ref in m_ref.named_parameters():
            g = p_ref.grad
            st = ref_states[p_ref]
            if p_ref.ndim in (2, 3) and not any(t in name for t in ("tok_emb", "lm_head", "router")):
                buf = st["momentum_buffer"]
                buf.lerp_(g, 1.0 - 0.95)
                upd = g.lerp(buf, 0.95)
                ortho = newton_schulz_orthogonalize(upd, steps=5)
                scale = 0.2 * (max(p_ref.shape[-2], p_ref.shape[-1]) ** 0.5)
                p_ref.mul_(1.0 - 1e-3 * 0.1)
                p_ref.add_(ortho.to(p_ref.dtype), alpha=-1e-3 * scale)
            else:
                s = (int(st["step"].item()) if isinstance(st["step"], torch.Tensor) else int(st["step"])) + 1
                exp_avg = st["exp_avg"]
                exp_avg_sq = st["exp_avg_sq"]
                exp_avg.lerp_(g.float(), 1.0 - 0.9)
                exp_avg_sq.lerp_(g.float() * g.float(), 1.0 - 0.95)
                bc1 = 1.0 - 0.9**s
                bc2 = 1.0 - 0.95**s
                step_dir = (exp_avg / bc1) / ((exp_avg_sq / bc2).sqrt().add_(1e-8))
                if p_ref.ndim >= 2:
                    p_ref.mul_(1.0 - 5e-4 * 0.1)
                p_ref.add_(step_dir.to(p_ref.dtype), alpha=-5e-4)

    for (name, p_ref), p_res in zip(m_ref.named_parameters(), m_resumed.parameters()):
        assert torch.allclose(p_ref, p_res, atol=1e-6, rtol=1e-6), f"Mismatch in {name}"


def test_prefetching_loader_exact_parity(tmp_path: Path) -> None:
    tok = _train_tiny_tokenizer(mode="modality_aware", vocab_size=1024)
    data_root = tmp_path / "shards"
    for dom in ("papers", "chemistry"):
        prepare_domain_shards(
            domain=dom,
            tokenizer=tok,
            out_dir=data_root,
            records=_iter_synthetic_smoke_records(dom, 20),
            shard_tokens=200,
            val_tokens=150,
            min_val_docs=3,
        )

    weights = {"papers": 0.6, "chemistry": 0.4}
    loader = MultiDomainDataLoader(data_root, weights, batch_size=2, seq_len=16, seed=7)
    with PrefetchingMultiDomainLoader(loader, start_step=2, max_steps=6, grad_accum=3, max_prefetch=2) as pre:
        for step in range(2, 6):
            for micro in range(3):
                xp, yp, pp = pre.next_batch(step, micro_step=micro)
                xs, ys, ps = loader.get_batch(step, micro_step=micro)
                assert torch.equal(xp, xs) and torch.equal(yp, ys) and torch.equal(pp, ps)


def test_moe_routing_zero_graph_breaks(monkeypatch) -> None:
    cfg = ModelConfig.from_toml(ROOT / "configs" / "models.toml", "smoke")
    moe = FemtoScienceMoE(cfg).blocks[1].ffn
    moe.train()
    monkeypatch.setattr(moe, "_run_routed_experts", lambda xs, _counts: xs)
    x = torch.randn(2, 16, cfg.d_model)
    torch._dynamo.reset()
    exp = torch._dynamo.explain(moe)(x)
    assert exp.graph_break_count == 0, f"Unexpected MoE graph breaks: {exp.break_reasons}"
    assert exp.graph_count == 1
    torch._dynamo.reset()
