"""Unit tests for P0 readiness: MTP SFT masking, doc masks, KV-cache/MTP-1 decoding, and CORE eval."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import torch

from femtoscience.data.loader import compute_position_and_doc_ids
from femtoscience.eval_core import evaluate_core_bundle, format_core_table
from femtoscience.infer import generate_cached, generate_mtp_speculative
from femtoscience.model import FemtoScienceMoE, ModelConfig
from femtoscience.tokenizer import FemtoScienceTokenizer

ROOT = Path(__file__).resolve().parents[1]


def _make_smoke_model(*, use_mtp: bool = True, seed: int = 123) -> FemtoScienceMoE:
    torch.manual_seed(seed)
    cfg = ModelConfig.from_toml(ROOT / "configs" / "models.toml", "smoke", use_mtp=use_mtp, seq_len=64)
    model = FemtoScienceMoE(cfg)
    model.eval()
    return model


def test_mtp_sft_masked_targets_and_eos_boundaries() -> None:
    torch.manual_seed(17)
    eos_id = 5
    model = _make_smoke_model(use_mtp=True)
    model.train()

    x = torch.tensor([[10, 11, 12, eos_id, 20, 21, 22, 23]], dtype=torch.long)
    # Prompt region (first 4 tokens including eos_id) is masked out; assistant starts at index 4.
    y_masked = torch.tensor([[-100, -100, -100, -100, 21, 22, 23, eos_id]], dtype=torch.long)
    pos = compute_position_and_doc_ids(x, eos_id=eos_id)[0]

    # Verify MTP uses real input_ids[:, 1:] embeddings rather than corrupted <bos>=0 on masked prompts
    model_clone = copy.deepcopy(model)
    out = model(x, targets=y_masked, position_ids=pos, eos_id=eos_id)
    assert torch.isfinite(out["loss"]) and torch.isfinite(out["mtp_loss"])
    out["loss"].backward()
    assert model.mtp is not None and torch.isfinite(model.mtp.proj.weight.grad).all()

    # Altering BOS token embedding must NOT change loss when BOS is never present in x or y
    with torch.no_grad():
        model_clone.tok_emb.weight[0].add_(50.0)
    out2 = model_clone(x, targets=y_masked, position_ids=pos, eos_id=eos_id)
    assert torch.allclose(out["ce_loss"], out2["ce_loss"], atol=1e-6)
    assert torch.allclose(out["mtp_loss"], out2["mtp_loss"], atol=1e-6)


def test_doc_mask_isolation_exact() -> None:
    eos_id = 7
    model = _make_smoke_model(use_mtp=True, seed=5)
    # Two packed documents separated by eos_id=7: doc 0 is [10..eos], doc 1 is [30..35]
    x_a = torch.tensor([[10, 11, 12, 13, eos_id, 30, 31, 32, 33, 34]], dtype=torch.long)
    x_b = torch.tensor([[99, 88, 77, 66, eos_id, 30, 31, 32, 33, 34]], dtype=torch.long)

    pos_a, doc_a = compute_position_and_doc_ids(x_a, eos_id=eos_id)
    pos_b, doc_b = compute_position_and_doc_ids(x_b, eos_id=eos_id)
    assert doc_a.tolist() == [[0, 0, 0, 0, 0, 1, 1, 1, 1, 1]]
    assert pos_a.tolist() == [[0, 1, 2, 3, 4, 0, 1, 2, 3, 4]]
    assert torch.equal(doc_a, doc_b) and torch.equal(pos_a, pos_b)

    with torch.no_grad():
        logits_a = model(x_a, position_ids=pos_a, doc_ids=doc_a)["logits"]
        logits_b = model(x_b, position_ids=pos_b, doc_ids=doc_b)["logits"]
        logits_unmasked_a = model(x_a, position_ids=pos_a)["logits"]
        logits_unmasked_b = model(x_b, position_ids=pos_b)["logits"]

    doc1_diff = (logits_a[:, 5:, :] - logits_b[:, 5:, :]).abs().max().item()
    unmasked_diff = (logits_unmasked_a[:, 5:, :] - logits_unmasked_b[:, 5:, :]).abs().max().item()
    assert unmasked_diff > 1e-3, "Expected doc 0 to leak without doc_ids"
    assert doc1_diff < 1e-5, f"Cross-document leakage detected: {doc1_diff}"

    # Verify MTP loss isolation when targets on doc 0 are masked to -100
    targets = torch.tensor([[-100, -100, -100, -100, -100, 31, 32, 33, 34, eos_id]], dtype=torch.long)
    with torch.no_grad():
        loss_a = model(x_a, targets=targets, position_ids=pos_a, eos_id=eos_id, doc_ids=doc_a)
        loss_b = model(x_b, targets=targets, position_ids=pos_b, eos_id=eos_id, doc_ids=doc_b)
    assert torch.allclose(loss_a["ce_loss"], loss_b["ce_loss"], atol=1e-6)
    assert torch.allclose(loss_a["mtp_loss"], loss_b["mtp_loss"], atol=1e-6)


def test_kv_cache_and_mtp_speculative_greedy_parity() -> None:
    model = _make_smoke_model(use_mtp=True, seed=21)
    prompts = [
        [12],
        [15, 22, 33, 44, 55, 66, 77, 88, 99, 101, 111],
        [42, 43, 44],
    ]
    max_new = 14

    refs = [
        model.generate(torch.tensor([p], dtype=torch.long), max_new_tokens=max_new, temperature=0.0)[
            0, len(p) :
        ].tolist()
        for p in prompts
    ]

    # Single + batched left-padded cached generation must match reference exactly
    cached_batched = generate_cached(model, prompts, max_new_tokens=max_new, temperature=0.0)
    assert cached_batched == refs

    for p, ref in zip(prompts, refs):
        single = generate_cached(model, [p], max_new_tokens=max_new, temperature=0.0)[0]
        assert single == ref

        spec_toks, stats = generate_mtp_speculative(model, p, max_new_tokens=max_new, temperature=0.0)
        assert spec_toks == ref, f"Speculative mismatch for prompt len {len(p)}: {spec_toks} vs {ref}"
        assert stats["drafts_proposed"] > 0

    # Stop token & stochastic top_p sampling sanity
    stop_id = refs[1][4]
    stopped_cached = generate_cached(
        model, [prompts[1]], max_new_tokens=max_new, temperature=0.0, stop_token_ids=[stop_id]
    )[0]
    stopped_spec, _ = generate_mtp_speculative(
        model, prompts[1], max_new_tokens=max_new, temperature=0.0, stop_token_ids=[stop_id]
    )
    assert stopped_cached == refs[1][:5]
    assert stopped_spec == refs[1][:5]

    torch.manual_seed(9)
    stoch_c = generate_cached(
        model, [prompts[2]], max_new_tokens=6, temperature=0.8, top_p=0.95
    )[0]
    stoch_s, stats_s = generate_mtp_speculative(
        model, prompts[2], max_new_tokens=6, temperature=0.8, top_p=0.95
    )
    assert len(stoch_c) == 6 and len(stoch_s) == 6
    assert all(0 <= t < model.cfg.vocab_size for t in stoch_s)
    assert stats_s["tokens_generated"] == 6.0


def test_eval_core_bundle_end_to_end(tmp_path: Path) -> None:
    docs = [
        "Question: What is two plus two? Answer: four",
        "Science studies matter, energy, chemistry, atoms, and cells.",
        "Paris is the capital of France. Berlin is the capital of Germany.",
        "Complete sequence: A B C",
    ]
    tok = FemtoScienceTokenizer.train(docs, vocab_size=1024, mode="modality_aware", min_frequency=1)
    # Match tokenizer vocab_size (1024)
    cfg = ModelConfig.from_toml(ROOT / "configs" / "models.toml", "smoke", vocab_size=tok.vocab_size, use_mtp=False)
    model = FemtoScienceMoE(cfg)
    model.eval()

    bundle = tmp_path / "eval_bundle"
    (bundle / "eval_data" / "wk").mkdir(parents=True)
    (bundle / "eval_data" / "lu").mkdir(parents=True)

    (bundle / "core.yaml").write_text(
        """icl_tasks:
- label: mc_task
  dataset_uri: wk/mc.jsonl
  num_fewshot: [1]
  icl_task_type: multiple_choice
  continuation_delimiter: "\\nAnswer: "
- label: schema_task
  dataset_uri: lu/schema.jsonl
  num_fewshot: [0]
  icl_task_type: schema
- label: lm_task
  dataset_uri: wk/lm.jsonl
  num_fewshot: [1]
  icl_task_type: language_modeling
  has_categories: true
"""
    )
    (bundle / "eval_meta_data.csv").write_text(
        "Eval Task,Task Category,Task Type,#shots,#datapoints,Random baseline,Centered Metric?,Description\n"
        "mc_task,wk,multiple choice,1,2,25,,mc\n"
        "schema_task,lu,schema,0,2,50,,schema\n"
        "lm_task,wk,language modeling,1,2,0,,lm\n"
    )
    (bundle / "openai-community-gpt2-xl.csv").write_text(
        "Task,Accuracy,Centered\n"
        "mc_task,0.500000,0.333333\n"
        "schema_task,0.750000,0.500000\n"
        "lm_task,0.250000,0.250000\n"
        "CORE,,0.361111\n"
    )

    (bundle / "eval_data" / "wk" / "mc.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"query": "Question: Capital of France?", "choices": ["Paris", "Berlin", "Rome", "Madrid"], "gold": 0}),
                json.dumps({"query": "Question: Two plus two?", "choices": ["three", "four", "five", "six"], "gold": 1}),
            ]
        )
        + "\n"
    )
    (bundle / "eval_data" / "lu" / "schema.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"context_options": ["Paris is the", "Berlin is the"], "continuation": "capital of France.", "gold": 0}),
                json.dumps({"context_options": ["Cells build", "Atoms build"], "continuation": "molecules.", "gold": 1}),
            ]
        )
        + "\n"
    )
    (bundle / "eval_data" / "wk" / "lm.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"context": "France capital:", "continuation": "Paris", "category": "geo"}),
                json.dumps({"context": "Germany capital:", "continuation": "Berlin", "category": "geo"}),
            ]
        )
        + "\n"
    )

    for mode in ("none", "eos"):
        res = evaluate_core_bundle(model, tok, bundle, prefix_mode=mode, batch_size=2, max_examples=0)
        assert set(res["tasks"].keys()) == {"mc_task", "schema_task", "lm_task"}
        expected_core = sum(m["centered"] for m in res["tasks"].values()) / 3.0
        assert abs(res["core_score"] - expected_core) < 1e-12

    table = format_core_table(res, ref_csv=bundle / "openai-community-gpt2-xl.csv")
    assert "GPT-2 XL Centered" in table and "**CORE**" in table


@torch.no_grad()
def test_forward_norm_hidden_parity() -> None:
    model = _make_smoke_model(use_mtp=True, seed=99)
    eos_id = 3
    x = torch.randint(10, model.cfg.vocab_size, (3, 18))
    x[1, 7] = eos_id
    pos = compute_position_and_doc_ids(x, eos_id=eos_id)[0]

    logits_full = model(x, position_ids=pos)["logits"]
    logits_hidden = model.lm_head(model.forward_norm_hidden(x, position_ids=pos))
    assert torch.allclose(logits_full, logits_hidden, atol=1e-5)


@torch.no_grad()
def test_context_extension_state_dict_and_prebuilt_doc_masks() -> None:
    from femtoscience.model import _build_doc_mask

    cfg_short = ModelConfig.from_toml(ROOT / "configs" / "models.toml", "smoke", seq_len=64, use_mtp=True)
    cfg_long = ModelConfig.from_toml(ROOT / "configs" / "models.toml", "smoke", seq_len=128, use_mtp=True)
    m_short = FemtoScienceMoE(cfg_short)
    m_long = FemtoScienceMoE(cfg_long)
    m_long.load_state_dict(m_short.state_dict(), strict=True)
    m_long.eval()

    x = torch.randint(4, cfg_long.vocab_size, (2, 16))
    x[0, 5] = 3
    x[1, 9] = 3
    y = torch.randint(4, cfg_long.vocab_size, (2, 16))
    pos, doc_ids = compute_position_and_doc_ids(x, eos_id=3)

    out_direct = m_long(x, targets=y, position_ids=pos, eos_id=3, doc_ids=doc_ids)
    bm, am = _build_doc_mask(doc_ids)
    mbm, mam = _build_doc_mask(doc_ids[:, :-1])
    out_prebuilt = m_long(
        x,
        targets=y,
        position_ids=pos,
        eos_id=3,
        doc_ids=doc_ids,
        block_mask=bm,
        attn_mask=am,
        mtp_block_mask=mbm,
        mtp_attn_mask=mam,
    )
    assert torch.allclose(out_direct["loss"], out_prebuilt["loss"], atol=1e-6)
    assert torch.allclose(out_direct["ce_loss"], out_prebuilt["ce_loss"], atol=1e-6)
    assert torch.allclose(out_direct["mtp_loss"], out_prebuilt["mtp_loss"], atol=1e-6)


@torch.no_grad()
def test_evaluate_domains_chunked_ce_and_doc_mask(tmp_path: Path) -> None:
    import numpy as np
    import torch.nn.functional as F

    from femtoscience.eval import evaluate_domains

    model = _make_smoke_model(use_mtp=False, seed=42)
    eos_id = 3
    seq_len = 16
    dom_dir = tmp_path / "toy"
    dom_dir.mkdir(parents=True)

    # Window of seq_len + 1 tokens with an interior eos_id separating two packed documents.
    toks = np.array([10, 11, 12, 13, 14, eos_id, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30], dtype=np.uint16)
    val_path = dom_dir / "val.bin"
    toks.tofile(val_path)
    (dom_dir / "manifest.json").write_text(
        json.dumps(
            {
                "domain": "toy",
                "eos_id": eos_id,
                "train_shards": [],
                "val_shard": {"file": "val.bin", "tokens": len(toks)},
            }
        )
    )

    x = torch.from_numpy(toks[:-1].astype(np.int64)).unsqueeze(0)
    y = torch.from_numpy(toks[1:].astype(np.int64)).unsqueeze(0)
    pos_ids, doc_ids = compute_position_and_doc_ids(x, eos_id=eos_id)

    ref_unmasked_logits = model(x, position_ids=pos_ids)["logits"]
    ref_unmasked_loss = float(
        F.cross_entropy(ref_unmasked_logits.float().view(-1, model.cfg.vocab_size), y.view(-1)).item()
    )
    ref_masked_logits = model(x, position_ids=pos_ids, doc_ids=doc_ids)["logits"]
    ref_masked_loss = float(
        F.cross_entropy(ref_masked_logits.float().view(-1, model.cfg.vocab_size), y.view(-1)).item()
    )
    assert abs(ref_masked_loss - ref_unmasked_loss) > 1e-3

    res_unmasked = evaluate_domains(
        model,
        data_root=tmp_path,
        weights={"toy": 1.0},
        batch_size=1,
        seq_len=seq_len,
        max_batches=1,
        device="cpu",
        doc_mask=False,
        ce_chunk_size=5,
    )
    res_masked = evaluate_domains(
        model,
        data_root=tmp_path,
        weights={"toy": 1.0},
        batch_size=1,
        seq_len=seq_len,
        max_batches=1,
        device="cpu",
        doc_mask=True,
        ce_chunk_size=5,
    )

    assert abs(res_unmasked["toy"]["loss"] - ref_unmasked_loss) < 1e-5
    assert abs(res_masked["toy"]["loss"] - ref_masked_loss) < 1e-5
    assert abs(res_masked["toy"]["loss"] - res_unmasked["toy"]["loss"]) > 1e-3
