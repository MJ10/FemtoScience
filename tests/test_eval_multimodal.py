"""CPU tests for the scientific-probe harness and the long-context evaluator (tiny synthetic data)."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

import femtoscience.eval_multimodal as mm
from femtoscience.model import FemtoScienceMoE, ModelConfig
from femtoscience.tokenizer import FemtoScienceTokenizer

ROOT = Path(__file__).resolve().parents[1]
SEQ_A = "MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDIAYLRSLGYNIVATPRGYVLAGG"


def _make_tok() -> FemtoScienceTokenizer:
    docs = [
        "Aspirin [START_SMILES]CC(=O)Oc1ccccc1C(=O)O[END_SMILES] inhibits COX enzymes.",
        "Protein [START_AMINO]MKTVRQERLKSIVRILERSKEPVSGAQLAEELSVSRQVIVQDI[END_AMINO] enzyme.",
        "DNA [START_DNA]ATGCGATACGCTAGCTAGCATCGATCGATGCTAGCTAGCATCG[END_DNA] promoter.",
        "Question: Which unit measures force?\nAnswer: Newton. Décision über Kraft – 力.",
    ]
    return FemtoScienceTokenizer.train(docs, vocab_size=1024, mode="modality_aware", min_frequency=1)


def _make_ckpt(tmp_path: Path, tok: FemtoScienceTokenizer, *, seq_len: int = 128) -> tuple[Path, Path]:
    torch.manual_seed(0)
    cfg = ModelConfig.from_toml(ROOT / "configs" / "models.toml", "smoke", vocab_size=tok.vocab_size, seq_len=seq_len)
    model = FemtoScienceMoE(cfg)
    tok_dir = tmp_path / "tok"
    tok.save(tok_dir)
    ckpt = tmp_path / "step_0050000.pt"
    torch.save({"step": 50000, "model_cfg": dataclasses.asdict(cfg), "model": model.state_dict()}, ckpt)
    return ckpt, tok_dir


def _fake_datasets() -> dict[tuple[str, str | None], dict[str, list[dict[str, Any]]]]:
    dna_rows = [
        {"sequence": ("AAATAAAT" if i % 2 == 0 else "CCCGCCCG") * 6, "label": i % 2, "task": "promoter_tata"}
        for i in range(48)
    ]
    return {
        ("InstaDeepAI/nucleotide_transformer_downstream_tasks_revised", None): {"train": dna_rows, "test": dna_rows},
        ("jablonkagroup/chebi_20", "raw_data"): {
            "test": [{"SMILES": "CC(=O)Oc1ccccc1C(=O)O", "description": f"aspirin {i}"} for i in range(60)]
        },
        ("jablonkagroup/ChemBench", "general_chemistry"): {
            "train": [
                {"input": "What is the formula of water?", "target_scores": {"H2O": 1, "CO2": 0, "CH4": 0}},
                {"input": "What is 2+2?", "target": "4"},
            ]
        },
        ("futurehouse/lab-bench", "SeqQA"): {
            "train": [
                {
                    "question": "Start codon of ATGCGATACGCTAGCTAGCATCGATCG?",
                    "ideal": "ATG",
                    "distractors": ["TTT", "GGG"],
                }
            ]
        },
        ("qiaojin/PubMedQA", "pqa_labeled"): {
            "train": [{"question": "Does it bind?", "context": {"contexts": ["It binds."]}, "final_decision": "yes"}]
        },
        ("allenai/sciq", None): {
            "test": [
                {
                    "question": "Unit of force?",
                    "correct_answer": "Newton",
                    "distractor1": "Joule",
                    "distractor2": "Watt",
                    "distractor3": "Volt",
                }
            ]
        },
    }


def _write_external(cache: Path) -> None:
    ext = cache / "external" / "llm_bioseq_probe" / "data"
    ext.mkdir(parents=True)
    (ext / "confirm_sequences.tsv").write_text(
        f"accession\tcuts\tsequence\nP001\t10,20,30,40,50\t{SEQ_A}\nP002\t12,22,32,42,52\t{SEQ_A[::-1]}\n",
        encoding="utf-8",
    )
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    pg = cache / "external" / "proteingym" / "DMS_substitutions"
    pg.mkdir(parents=True)
    muts = [f"K2{aa}" for aa in "ACDEFGHILMNP"] + ["K2A:R3A"]  # the multi-mutant row is ignored
    pq.write_table(
        pa.table(
            {
                "DMS_id": ["ASSAY_1"] * len(muts),
                "target_seq": [SEQ_A] * len(muts),
                "mutant": muts,
                "DMS_score": [float(i) for i in range(len(muts))],
            }
        ),
        pg / "train-00000-of-00001.parquet",
    )


def test_suite_smoke_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tok = _make_tok()
    ckpt, tok_dir = _make_ckpt(tmp_path, tok)
    cache = tmp_path / "cache"
    _write_external(cache)
    fakes = _fake_datasets()

    def fake_load(_cache_dir: Path, repo: str, subset: str | None = None) -> Any:
        if (repo, subset) not in fakes:
            raise FileNotFoundError(f"unmocked dataset {(repo, subset)}")
        return fakes[(repo, subset)]

    monkeypatch.setattr(mm, "_load_dataset", fake_load)
    backend = mm.FemtoScienceBackend(ckpt, tok_dir, device="cpu", batch_size=4)
    assert backend.name == "step_0050000.pt@50000" and backend.max_length == 128

    report = mm.run_suite(backend, cache, max_per_task=12, probe_seed=0)
    prot = report["protein_probe"]
    assert prot["confirm_668"]["n_items"] == 2.0 and prot["confirm_668"]["n_cuts"] == 10.0
    assert prot["confirm_668"]["in_modality_rate"] >= 0.0
    assert prot["dset_2026"]["skipped"] is True
    assert report["protein_dms"]["skipped"] is False and report["protein_dms"]["num_assays"] == 1
    assert set(report["dna_probe"]["linear_probe_tasks"]) == {"promoter_tata"}
    smi = report["smiles"]
    assert smi["n_mols"] == 12
    for kind in ("tagged", "plain"):
        assert 0.0 <= smi[kind]["bracket_balance_rate"] <= 1.0
        assert "rdkit_validity_rate" in smi[kind]
    # The numeric ChemBench item counts towards the cap but only the MCQ is scored.
    assert report["chembench"]["n_items"] == {"general_chemistry": 1}
    assert report["lab_bench"]["subsets"]["SeqQA"] in {0.0, 1.0}
    assert report["biomed_qa"]["pubmedqa_n"] == 1 and report["biomed_qa"]["sciq_n"] == 1
    assert report["meta"]["prompt_style"] == "base"

    md = mm.format_comparison_table([report])
    for col in ("Protein bits", "DMS ρ", "DNA MCC", "SMILES RDKit", "PlainSMI balanced", "ChemBench", "SciQ"):
        assert col in md
    out = tmp_path / "r.json"
    out.write_text(json.dumps(report))
    monkeypatch.setattr(sys, "argv", ["eval_multimodal", "--compare", str(out)])
    mm.main()


def test_dna_probe_stratified_and_seeded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [{"id": i, "label": 0} for i in range(40)] + [{"id": 40 + i, "label": 1} for i in range(40)]
    sampled = mm._stratified_sample_rows(rows, max_n=20, seed=123)
    assert [int(r["label"]) for r in sampled].count(0) == 10

    tok = _make_tok()
    ckpt, tok_dir = _make_ckpt(tmp_path, tok)
    grouped = [{"sequence": "AAATAAAT" * 6, "label": 0, "task": "promoter_tata"} for _ in range(40)] + [
        {"sequence": "CCCGCCCG" * 6, "label": 1, "task": "promoter_tata"} for _ in range(40)
    ]
    monkeypatch.setattr(mm, "_load_dataset", lambda *_a, **_k: {"train": grouped, "test": grouped})
    backend = mm.FemtoScienceBackend(ckpt, tok_dir, device="cpu", batch_size=8)
    r1 = mm.eval_dna_probe(backend, tmp_path, max_probe_train=20, max_probe_test=20, probe_seed=7)
    torch.rand(5)  # perturb the global RNG: a seeded probe must not care
    r2 = mm.eval_dna_probe(backend, tmp_path, max_probe_train=20, max_probe_test=20, probe_seed=7)
    assert r1 == r2
    assert r1["linear_probe_macro_mcc"] > 0.5


def test_metric_helpers() -> None:
    assert mm._spearman_rho([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert mm._spearman_rho([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert mm._mcc(np.array([0, 1, 0, 1]), np.array([0, 1, 0, 1])) == pytest.approx(1.0)
    assert mm._escape_galactica_spans("x [START_AMINO]MKV[END_AMINO] y") == (
        "x [START_AMINO]MSPL1T-TH1S-Pl3A5EKSPL1T-TH1S-Pl3A5EV[END_AMINO] y"
    )
    gold = ["CC(=O)Oc1ccccc1C(=O)O"]
    res = mm._smiles_completion_scores(gold, ["c1C(=O)O[END_SMILES] trailing"], tagged=True)
    assert res["bracket_balance_rate"] == 1.0
    res = mm._smiles_completion_scores(gold, ["((("], tagged=False)
    assert res["bracket_balance_rate"] == 0.0
    if res["rdkit_validity_rate"] is not None:
        assert res["rdkit_validity_rate"] == 0.0


# --------------------------------------------------------------------------------------------
# scripts/eval_long_context.py
# --------------------------------------------------------------------------------------------


def _load_long_ctx() -> Any:
    path = ROOT / "scripts" / "eval_long_context.py"
    spec = importlib.util.spec_from_file_location("eval_long_context", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_token_byte_lengths_match_decode() -> None:
    lc = _load_long_ctx()
    tok = _make_tok()
    table = lc.token_byte_lengths(tok)
    text = "Décision 力 [START_AMINO]MKTV[END_AMINO] and [START_SMILES]CC(=O)O[END_SMILES] <|eos|>"
    ids = tok.encode(text) + [tok.eos_id]
    assert int(table[ids].sum()) == len(tok.decode(ids).encode("utf-8"))


def test_long_context_doc_mode_isolates_documents(tmp_path: Path) -> None:
    lc = _load_long_ctx()
    tok = _make_tok()
    ckpt, tok_dir = _make_ckpt(tmp_path, tok, seq_len=64)
    eos = tok.eos_id
    rng = np.random.default_rng(0)
    doc_a = rng.integers(100, 600, size=20)
    doc_b = rng.integers(100, 600, size=20)
    tail = rng.integers(100, 600, size=24)
    # Same last document, different preceding documents.
    win1 = np.concatenate([doc_a, [eos], tail, [eos]]).astype(np.int64)
    win2 = np.concatenate([doc_b, [eos], tail, [eos]]).astype(np.int64)

    model = FemtoScienceMoE(ModelConfig(**torch.load(ckpt, weights_only=False)["model_cfg"]))
    model.load_state_dict(torch.load(ckpt, weights_only=False)["model"])
    model.eval()
    chunks = [(win1[:-1], win1[1:]), (win2[:-1], win2[1:])]
    dev = torch.device("cpu")
    doc = lc._score_chunks_per_token(model, chunks, batch_size=2, device=dev, mode="doc", eos_id=eos)
    win = lc._score_chunks_per_token(model, chunks, batch_size=2, device=dev, mode="window", eos_id=eos)
    s = len(doc_a) + 1  # first input position of the shared tail document
    np.testing.assert_allclose(doc[0][s:], doc[1][s:], rtol=1e-5, atol=1e-5)
    assert not np.allclose(win[0][s:], win[1][s:], atol=1e-5)

    pos = lc.doc_positions(win1[:-1], eos)
    assert pos[0] == 0 and pos[s] == 0 and pos[s - 1] == len(doc_a)

    # End-to-end on a fake corpus: doc mode reports doc-position buckets with token counts.
    for dom in ("papers", "dna"):
        d = tmp_path / "corpus" / dom
        d.mkdir(parents=True)
        stream = np.concatenate([win1, win2, win1, win2]).astype(np.uint16)
        stream.tofile(d / "val.bin")
        (d / "manifest.json").write_text(json.dumps({"eos_id": eos}))
    rep = lc.run_long_context_eval(
        ckpt_paths=[ckpt],
        tokenizer_path=tok_dir,
        data_root=tmp_path / "corpus",
        domains=["papers", "dna", "missing"],
        seq_len=32,
        seqs_per_domain=3,
        modes=["window", "doc"],
    )
    entry = rep["checkpoints"][0]["modes"]
    assert set(entry) == {"window", "doc"}
    first = entry["doc"]["doc_buckets"]["0-1k"]
    assert first["tokens"] == 2 * 3 * 32 and first["bpb"] is not None
    assert entry["doc"]["doc_buckets"]["1k-2k"]["tokens"] == 0
    assert entry["window"]["domains"]["dna"]["overall"]["tokens"] == 3 * 32
    assert rep["domain_doc_stats"]["dna"]["segments"] > 0
    md = lc.format_long_context_markdown(rep)
    assert "position inside the document" in md and "`dna`" in md
