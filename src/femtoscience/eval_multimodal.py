"""Zero-shot scientific probes for FemtoScience base checkpoints and Galactica baselines.

This is the harness behind the README table "Scientific probes vs Galactica". Every probe is
zero-shot log-likelihood scoring or greedy decoding with the plain ``Question: ...\\nAnswer:`` base
prompt (no chat template, no tools):

  protein_probe    next-residue NLL of 668 dark (DUF) proteins vs a residue-shuffled control
                   (LLM-bioseq-probe ``confirm_sequences.tsv``); "Protein bits" = bits/residue gain
  protein_dms      ProteinGym DMS substitutions, WT-marginal log-ratio, mean Spearman rho over assays
  dna_probe        frozen mean-pooled hidden states + linear probe on 6 Nucleotide Transformer
                   tasks, macro MCC
  smiles           complete the second half of 80 ChEBI-20 molecules, tagged ``[START_SMILES]``
                   and plain ``SMILES: `` prompts; RDKit validity and a bracket-balance heuristic
  chembench        9 ChemBench subsets, multiple-choice items only (max 120 per subset), macro acc
  lab_bench        6 LAB-Bench text subsets (max 120 per subset), macro acc
  pubmedqa / sciq  first 200 PubMedQA (pqa_labeled) / SciQ test items

Data is read through ``datasets`` from ``<cache-dir>/datasets`` plus two non-HF inputs under
``<cache-dir>/external`` (see ``scripts/stage_eval_data.py``). Usage::

    python -m femtoscience.eval_multimodal --ckpt step_0019073.pt --tokenizer tok/ \\
        --cache-dir $FEMTOSCIENCE_EVAL_CACHE --out-json mm_s3.json
    python -m femtoscience.eval_multimodal --hf-model facebook/galactica-1.3b \\
        --cache-dir $FEMTOSCIENCE_EVAL_CACHE --out-json mm_gal13.json
    python -m femtoscience.eval_multimodal --compare mm_*.json
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
import torch.nn.functional as F

from femtoscience.data.loader import compute_position_ids
from femtoscience.hub import load_pretrained
from femtoscience.infer import generate_cached
from femtoscience.tokenizer import FemtoScienceTokenizer

_STD_AA = "ACDEFGHIKLMNPQRSTVWY"
_DNA4 = "ACGT"
_INLINE_BIO_DNA_RE = re.compile(r"\b([ACGT]{24,})\b")
_INLINE_BIO_AA_RE = re.compile(r"\b([ACDEFGHIKLMNPQRSTVWY]{24,})\b")
_GAL_SPAN_RE = re.compile(
    r"(\[START_SMILES\].*?\[END_SMILES\]|\[START_AMINO\].*?\[END_AMINO\]|\[START_DNA\].*?\[END_DNA\])",
    re.DOTALL,
)

ALL_TASKS = ("protein_probe", "protein_dms", "dna_probe", "smiles", "chembench", "lab_bench", "biomed_qa")

NT_TASKS = (
    "promoter_tata",
    "promoter_no_tata",
    "enhancers",
    "splice_sites_donor",
    "splice_sites_acceptor",
    "splice_sites_donors",
    "splice_sites_acceptors",
    "H3K4me3",
)
CHEMBENCH_SUBSETS = (
    "analytical_chemistry",
    "chemical_preference",
    "general_chemistry",
    "inorganic_chemistry",
    "materials_science",
    "organic_chemistry",
    "physical_chemistry",
    "technical_chemistry",
    "toxicity_and_safety",
)
LAB_BENCH_SUBSETS = ("SeqQA", "CloningScenarios", "LitQA2", "ProtocolQA", "DbQA", "SuppQA")


class EvalBackend(Protocol):
    name: str
    step: int
    max_length: int

    def eos_id(self) -> int: ...
    def encode_text(self, text: str) -> list[int]: ...
    def encode_open_span(self, text: str, end_tag: str) -> list[int]: ...
    def decode_ids(self, ids: list[int]) -> str: ...
    def modality_vocab_ids(self, kind: str) -> dict[str, int]: ...
    def score_cuts(
        self, sequences: list[list[int]], cut_positions: list[list[int]], allowed_ids: list[int]
    ) -> tuple[list[list[dict[str, Any]]], list[float]]: ...
    def cut_logprobs(self, ids: list[int], cuts: list[int]) -> torch.Tensor: ...
    def mean_pooled_hidden(self, sequences: list[list[int]]) -> torch.Tensor: ...
    def score_mc_loglikelihood(self, pairs: list[tuple[str, str]]) -> list[float]: ...
    def generate_text(
        self, prompts: list[str], *, open_end_tag: str | None = None, max_new_tokens: int = 96
    ) -> list[str]: ...


# --------------------------------------------------------------------------------------------
# Small statistics helpers
# --------------------------------------------------------------------------------------------


def _seed_from_str(key: str) -> int:
    digest = hashlib.blake2b(key.encode("utf-8", errors="ignore"), digest_size=8).digest()
    return int.from_bytes(digest, "little")


def _spearman_rho(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 3:
        return float("nan")

    def _rank(vals: list[float]) -> np.ndarray:
        order = np.argsort(vals, kind="mergesort")
        ranks = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            j = i + 1
            while j < n and vals[order[j]] == vals[order[i]]:
                j += 1
            ranks[order[i:j]] = 0.5 * (i + j - 1) + 1.0
            i = j
        return ranks

    rx = _rank(xs)
    ry = _rank(ys)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    return float((rx * ry).sum() / denom) if denom > 1e-12 else 0.0


def _mcc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    classes = np.unique(np.concatenate([y_true, y_pred]))
    if len(classes) <= 1:
        return 0.0
    if len(classes) == 2:
        tp = float(((y_true == classes[1]) & (y_pred == classes[1])).sum())
        tn = float(((y_true == classes[0]) & (y_pred == classes[0])).sum())
        fp = float(((y_true == classes[0]) & (y_pred == classes[1])).sum())
        fn = float(((y_true == classes[1]) & (y_pred == classes[0])).sum())
        denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
        return (tp * tn - fp * fn) / denom if denom > 1e-12 else 0.0
    # Gorodkin multiclass MCC
    k = int(classes.max()) + 1
    cm = np.zeros((k, k), dtype=np.float64)
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        cm[t, p] += 1.0
    c = float(np.trace(cm))
    s = float(cm.sum())
    pk = cm.sum(axis=0)
    tk = cm.sum(axis=1)
    num = c * s - float(np.dot(pk, tk))
    den = math.sqrt(max(0.0, (s * s - float(np.dot(pk, pk))) * (s * s - float(np.dot(tk, tk)))))
    return num / den if den > 1e-12 else 0.0


def _fit_linear_probe_mcc(
    x_tr: torch.Tensor,
    y_tr: list[int],
    x_te: torch.Tensor,
    y_te: list[int],
    *,
    seed: int | None = None,
) -> float:
    """Fit a full-batch AdamW linear probe on L2-normalised features and return test MCC.

    With ``seed=None`` the probe is initialised from the global torch RNG (as in the logged runs),
    so the result depends on how much RNG model construction consumed; pass a seed to pin it.
    """
    if len(y_tr) < 10 or len(y_te) < 5 or len(set(y_tr)) < 2:
        return 0.0
    x_tr_f = F.normalize(x_tr.float(), dim=-1)
    x_te_f = F.normalize(x_te.float(), dim=-1)
    n_classes = int(max(max(y_tr), max(y_te))) + 1
    y_tr_t = torch.tensor(y_tr, dtype=torch.long)

    rng_ctx = torch.random.fork_rng(devices=[]) if seed is not None else contextlib.nullcontext()
    with rng_ctx:
        if seed is not None:
            torch.manual_seed(seed)
        clf = torch.nn.Linear(x_tr_f.shape[1], n_classes)
    opt = torch.optim.AdamW(clf.parameters(), lr=0.05, weight_decay=1e-2)
    for _ in range(100):
        opt.zero_grad()
        loss = F.cross_entropy(clf(x_tr_f), y_tr_t)
        loss.backward()
        opt.step()
    with torch.no_grad():
        preds = clf(x_te_f).argmax(dim=-1).numpy()
    return _mcc(np.asarray(y_te, dtype=np.int64), preds)


def _stratified_sample_rows(rows: list[dict[str, Any]], max_n: int, seed: int) -> list[dict[str, Any]]:
    """Deterministically shuffle within label classes and round-robin draw up to max_n."""
    if not rows or max_n <= 0:
        return []
    buckets: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        try:
            cls = int(row.get("label", 0))
        except (TypeError, ValueError):
            cls = 0
        buckets[cls].append(row)
    classes = sorted(buckets)
    for cls in classes:
        random.Random(seed + cls).shuffle(buckets[cls])
    out: list[dict[str, Any]] = []
    idx = 0
    while len(out) < max_n:
        added = False
        for cls in classes:
            bucket = buckets[cls]
            if idx < len(bucket):
                out.append(bucket[idx])
                added = True
                if len(out) >= max_n:
                    break
        if not added:
            break
        idx += 1
    return out


# --------------------------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------------------------


class FemtoScienceBackend:
    """Native backend: a training ``.pt`` or a release directory, fp32 weights + bf16 autocast."""

    def __init__(
        self,
        path: Path,
        tokenizer_path: Path | None = None,
        *,
        device: str | torch.device = "cpu",
        batch_size: int = 16,
    ) -> None:
        path = Path(path)
        self.device = torch.device(device)
        self.batch_size = batch_size
        tok_path = tokenizer_path if tokenizer_path is not None else path
        if not (Path(tok_path) / "tokenizer.json").exists():
            raise FileNotFoundError(f"No tokenizer.json under {tok_path}; pass --tokenizer")
        self.tokenizer = FemtoScienceTokenizer.load(tok_path)
        self.model, meta = load_pretrained(path, self.device, load_mtp=False)
        self.model.eval()
        self.step = int(meta.get("step", 0))
        self.name = f"{path.name}@{self.step}"
        self.max_length = int(self.model.cfg.seq_len)
        self._amp = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if self.device.type == "cuda"
            else contextlib.nullcontext()
        )

    def eos_id(self) -> int:
        return self.tokenizer.eos_id

    def encode_text(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_bos=False, add_eos=False)

    def encode_open_span(self, text: str, end_tag: str) -> list[int]:
        return self.tokenizer.encode_open_span(text, end_tag)

    def decode_ids(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=False)

    def modality_vocab_ids(self, kind: str) -> dict[str, int]:
        if kind == "amino":
            chars, fmt = _STD_AA, "[AA:{ch}]"
        elif kind == "dna":
            chars, fmt = _DNA4, "[DNA:{ch}]"
        else:
            raise ValueError(f"Unsupported modality kind: {kind}")
        out: dict[str, int] = {}
        for ch in chars:
            key = fmt.format(ch=ch)
            if key in self.tokenizer._atomic_str_to_id:
                out[ch] = self.tokenizer._atomic_str_to_id[key]
            else:
                ids = self.encode_text(ch)
                if len(ids) == 1:
                    out[ch] = ids[0]
        return out

    @torch.no_grad()
    def _forward_hidden(self, batch_seqs: list[list[int]]) -> tuple[torch.Tensor, list[int]]:
        # Right-padded with EOS; positions restart after EOS, as in training. No doc mask is needed
        # because each row holds one sequence and padding only follows it.
        lens = [min(len(s), self.max_length) for s in batch_seqs]
        x_cpu = torch.full((len(batch_seqs), max(1, max(lens))), self.eos_id(), dtype=torch.long)
        for i, (seq, n) in enumerate(zip(batch_seqs, lens)):
            if n > 0:
                x_cpu[i, :n] = torch.tensor(seq[:n], dtype=torch.long)
        x = x_cpu.to(self.device, non_blocking=True)
        pos = compute_position_ids(x, self.eos_id())
        with self._amp:
            h = self.model.forward_norm_hidden(x, position_ids=pos)
        return h, lens

    def _seq_nll(self, h_seq: torch.Tensor, tgt: list[int]) -> float:
        w = self.model.lm_head.weight
        tgt_t = torch.tensor(tgt, dtype=torch.long, device=self.device)
        total = 0.0
        for c0 in range(0, len(tgt), 512):
            c1 = min(len(tgt), c0 + 512)
            with self._amp:
                lg = F.linear(h_seq[c0:c1], w).float()
            total += float(F.cross_entropy(lg, tgt_t[c0:c1], reduction="sum").item())
        return total

    @torch.no_grad()
    def score_cuts(
        self, sequences: list[list[int]], cut_positions: list[list[int]], allowed_ids: list[int]
    ) -> tuple[list[list[dict[str, Any]]], list[float]]:
        """Per-cut next-token accuracy (restricted to ``allowed_ids`` and full vocab) + sequence NLL."""
        allowed_t = torch.tensor(allowed_ids, dtype=torch.long, device=self.device)
        allowed_set = set(allowed_ids)
        order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]), reverse=True)
        cut_out: list[list[dict[str, Any]]] = [[] for _ in sequences]
        nll_out = [0.0] * len(sequences)

        for b0 in range(0, len(order), self.batch_size):
            b_idx = order[b0 : b0 + self.batch_size]
            batch = [sequences[i][: self.max_length] for i in b_idx]
            h, lens = self._forward_hidden(batch)
            for li, oi in enumerate(b_idx):
                if lens[li] >= 2:
                    nll_out[oi] = self._seq_nll(h[li, : lens[li] - 1], batch[li][1 : lens[li]])

            flat_b: list[int] = []
            flat_t: list[int] = []
            flat_tgt: list[int] = []
            spans: list[tuple[int, int, int]] = []
            for li, oi in enumerate(b_idx):
                cuts = [c for c in cut_positions[oi] if 0 < c < lens[li]]
                spans.append((oi, len(flat_b), len(cuts)))
                for c in cuts:
                    flat_b.append(li)
                    flat_t.append(c - 1)
                    flat_tgt.append(batch[li][c])
            if not flat_b:
                continue
            bt = torch.tensor(flat_b, dtype=torch.long, device=self.device)
            tt = torch.tensor(flat_t, dtype=torch.long, device=self.device)
            with self._amp:
                logits = self.model.lm_head(h[bt, tt]).float()
            full_top = logits.argmax(dim=-1).tolist()
            rest_top = [allowed_ids[p] for p in logits[:, allowed_t].argmax(dim=-1).tolist()]
            tgt_t = torch.tensor(flat_tgt, dtype=torch.long, device=self.device)
            tgt_lps = F.log_softmax(logits, dim=-1).gather(-1, tgt_t.unsqueeze(-1)).squeeze(-1).tolist()
            for oi, off, cnt in spans:
                cut_out[oi] = [
                    {
                        "restricted_ok": rest_top[k] == flat_tgt[k],
                        "vocab_ok": full_top[k] == flat_tgt[k],
                        "in_modality": full_top[k] in allowed_set,
                        "tgt_logprob": float(tgt_lps[k]),
                    }
                    for k in range(off, off + cnt)
                ]
        return cut_out, nll_out

    @torch.no_grad()
    def cut_logprobs(self, ids: list[int], cuts: list[int]) -> torch.Tensor:
        """Log-softmax over the vocab for the token at each position in ``cuts`` (CPU, fp32)."""
        h, _ = self._forward_hidden([ids])
        t = torch.tensor([c - 1 for c in cuts], dtype=torch.long, device=self.device)
        with self._amp:
            lg = self.model.lm_head(h[0, t]).float()
        return F.log_softmax(lg, dim=-1).cpu()

    @torch.no_grad()
    def mean_pooled_hidden(self, sequences: list[list[int]]) -> torch.Tensor:
        d = self.model.cfg.d_model
        feats = torch.zeros((len(sequences), d), dtype=torch.float32)
        order = sorted(range(len(sequences)), key=lambda i: len(sequences[i]), reverse=True)
        for b0 in range(0, len(order), self.batch_size):
            b_idx = order[b0 : b0 + self.batch_size]
            h, lens = self._forward_hidden([sequences[i][: self.max_length] for i in b_idx])
            for li, oi in enumerate(b_idx):
                feats[oi] = h[li, : max(1, lens[li])].float().mean(dim=0).cpu()
        return feats

    @torch.no_grad()
    def score_mc_loglikelihood(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Length-normalised mean log-probability of each continuation given its prompt."""
        if not pairs:
            return []
        reqs = [(self.encode_text(p) or [self.eos_id()], self.encode_text(c) or [self.eos_id()]) for p, c in pairs]
        order = sorted(range(len(reqs)), key=lambda i: len(reqs[i][0]) + len(reqs[i][1]), reverse=True)
        scores = [float("-inf")] * len(reqs)
        for b0 in range(0, len(order), self.batch_size):
            b_idx = order[b0 : b0 + self.batch_size]
            seqs: list[list[int]] = []
            c_lens: list[int] = []
            for oi in b_idx:
                p_ids, c_ids = reqs[oi]
                full = (p_ids + c_ids)[-(self.max_length + 1) :]
                seqs.append(full)
                c_lens.append(min(len(c_ids), max(1, len(full) - 1)))

            x_cpu = torch.full((len(seqs), max(len(s) - 1 for s in seqs)), self.eos_id(), dtype=torch.long)
            flat_b: list[int] = []
            flat_t: list[int] = []
            flat_tgt: list[int] = []
            spans: list[tuple[int, int, int]] = []
            for li, (oi, full, c_len) in enumerate(zip(b_idx, seqs, c_lens)):
                inp = full[:-1]
                x_cpu[li, : len(inp)] = torch.tensor(inp, dtype=torch.long)
                start = len(inp) - c_len
                spans.append((oi, len(flat_b), c_len))
                for k, tid in enumerate(full[-c_len:]):
                    flat_b.append(li)
                    flat_t.append(start + k)
                    flat_tgt.append(tid)
            x = x_cpu.to(self.device, non_blocking=True)
            pos = compute_position_ids(x, self.eos_id())
            bt = torch.tensor(flat_b, dtype=torch.long, device=self.device)
            tt = torch.tensor(flat_t, dtype=torch.long, device=self.device)
            tg = torch.tensor(flat_tgt, dtype=torch.long, device=self.device)
            with self._amp:
                h = self.model.forward_norm_hidden(x, position_ids=pos)
                logits = self.model.lm_head(h[bt, tt]).float()
            lps = (-F.cross_entropy(logits, tg, reduction="none")).tolist()
            for oi, off, c_len in spans:
                scores[oi] = sum(lps[off : off + c_len]) / max(1, c_len)
        return scores

    @torch.no_grad()
    def generate_text(
        self, prompts: list[str], *, open_end_tag: str | None = None, max_new_tokens: int = 96
    ) -> list[str]:
        if not prompts:
            return []
        encoded = [self.encode_open_span(p, open_end_tag) if open_end_tag else self.encode_text(p) for p in prompts]
        max_ctx = max(1, self.max_length - max_new_tokens)
        encoded = [ids[-max_ctx:] or [self.eos_id()] for ids in encoded]
        out: list[str] = []
        for b0 in range(0, len(encoded), self.batch_size):
            gens = generate_cached(
                self.model,
                encoded[b0 : b0 + self.batch_size],
                max_new_tokens=max_new_tokens,
                temperature=0.0,
                top_p=1.0,
                stop_token_ids=[self.eos_id()],
                pad_token_id=self.tokenizer.pad_id,
                eos_id=self.eos_id(),
                return_full=False,
                device=self.device,
                compile_decode=(self.device.type == "cuda"),
            )
            out.extend(self.decode_ids(g) for g in gens)
        return out


def _escape_galactica_spans(text: str) -> str:
    """Galactica's character-split marker inside [START_*]...[END_*] spans (as in its paper/repo)."""

    def _sub(m: re.Match[str]) -> str:
        s = m.group(0)
        start = s[: s.index("]") + 1]
        end = s[s.rindex("[") :]
        return start + "SPL1T-TH1S-Pl3A5E".join(s[len(start) : len(s) - len(end)]) + end

    return _GAL_SPAN_RE.sub(_sub, text)


class HFCausalLMBackend:
    """Hugging Face causal LM backend (Galactica baselines); bf16 weights on CUDA."""

    def __init__(self, model_id_or_path: str, *, device: str | torch.device = "cpu", batch_size: int = 16) -> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = torch.device(device)
        self.batch_size = batch_size
        self.is_galactica = "galactica" in model_id_or_path.lower()
        self.step = 0
        self.name = model_id_or_path
        local_only = os.environ.get("HF_HUB_OFFLINE", "0") == "1"
        self.tok = AutoTokenizer.from_pretrained(model_id_or_path, local_files_only=local_only)
        if self.tok.pad_token_id is None:
            self.tok.pad_token_id = self.tok.eos_token_id or 0
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id_or_path, torch_dtype=dtype, local_files_only=local_only
        ).to(self.device)
        self.model.eval()
        self.max_length = int(getattr(self.model.config, "max_position_embeddings", 2048))

    def eos_id(self) -> int:
        return int(self.tok.eos_token_id or 0)

    def encode_text(self, text: str) -> list[int]:
        return self.tok.encode(_escape_galactica_spans(text) if self.is_galactica else text, add_special_tokens=False)

    def encode_open_span(self, text: str, end_tag: str) -> list[int]:
        ids = self.encode_text(text + end_tag)
        end_ids = self.tok.encode(end_tag, add_special_tokens=False)
        if len(end_ids) == 1 and ids and ids[-1] == end_ids[0]:
            return ids[:-1]
        return self.encode_text(text)

    def decode_ids(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=False)

    def modality_vocab_ids(self, kind: str) -> dict[str, int]:
        chars = _STD_AA if kind == "amino" else _DNA4
        tag_s, tag_e = ("[START_AMINO]", "[END_AMINO]") if kind == "amino" else ("[START_DNA]", "[END_DNA]")
        out: dict[str, int] = {}
        for ch in chars:
            span_ids = self.encode_text(f"{tag_s}{ch}{tag_e}")
            if len(span_ids) == 3:
                out[ch] = span_ids[1]
            else:
                ids = self.tok.encode(ch, add_special_tokens=False)
                if len(ids) == 1:
                    out[ch] = ids[0]
        return out

    @torch.no_grad()
    def _logits(self, seqs: list[list[int]]) -> tuple[torch.Tensor, list[int]]:
        lens = [min(len(s), self.max_length) for s in seqs]
        x = torch.full((len(seqs), max(1, max(lens))), int(self.tok.pad_token_id or 0), dtype=torch.long)
        mask = torch.zeros_like(x)
        for i, (s, n) in enumerate(zip(seqs, lens)):
            if n > 0:
                x[i, :n] = torch.tensor(s[:n], dtype=torch.long)
                mask[i, :n] = 1
        out = self.model(input_ids=x.to(self.device), attention_mask=mask.to(self.device))
        return out.logits.float(), lens

    @torch.no_grad()
    def score_cuts(
        self, sequences: list[list[int]], cut_positions: list[list[int]], allowed_ids: list[int]
    ) -> tuple[list[list[dict[str, Any]]], list[float]]:
        allowed_t = torch.tensor(allowed_ids, dtype=torch.long, device=self.device)
        allowed_set = set(allowed_ids)
        cut_out: list[list[dict[str, Any]]] = [[] for _ in sequences]
        nll_out = [0.0] * len(sequences)
        for b0 in range(0, len(sequences), self.batch_size):
            b_idx = list(range(b0, min(len(sequences), b0 + self.batch_size)))
            batch = [sequences[i][: self.max_length] for i in b_idx]
            logits, lens = self._logits(batch)
            for li, oi in enumerate(b_idx):
                n = lens[li]
                if n < 2:
                    continue
                tgts = torch.tensor(batch[li][1:n], dtype=torch.long, device=self.device)
                nll_out[oi] = float(F.cross_entropy(logits[li, : n - 1], tgts, reduction="sum").item())
                rows: list[dict[str, Any]] = []
                for c in cut_positions[oi]:
                    if not 0 < c < n:
                        continue
                    lg = logits[li, c - 1]
                    tgt_id = batch[li][c]
                    full_top = int(lg.argmax().item())
                    rows.append(
                        {
                            "restricted_ok": allowed_ids[int(lg[allowed_t].argmax().item())] == tgt_id,
                            "vocab_ok": full_top == tgt_id,
                            "in_modality": full_top in allowed_set,
                            "tgt_logprob": float(F.log_softmax(lg, dim=-1)[tgt_id].item()),
                        }
                    )
                cut_out[oi] = rows
        return cut_out, nll_out

    @torch.no_grad()
    def cut_logprobs(self, ids: list[int], cuts: list[int]) -> torch.Tensor:
        logits, _ = self._logits([ids])
        return F.log_softmax(logits[0, [c - 1 for c in cuts]], dim=-1).cpu()

    @torch.no_grad()
    def sequence_nll(self, sequences: list[list[int]], start_offsets: list[int]) -> list[float]:
        out = [0.0] * len(sequences)
        for b0 in range(0, len(sequences), self.batch_size):
            b_idx = list(range(b0, min(len(sequences), b0 + self.batch_size)))
            batch = [sequences[i][: self.max_length] for i in b_idx]
            logits, lens = self._logits(batch)
            for li, oi in enumerate(b_idx):
                n = lens[li]
                s_off = max(1, min(n - 1, start_offsets[oi]))
                if n <= s_off:
                    continue
                tgts = torch.tensor(batch[li][s_off:n], dtype=torch.long, device=self.device)
                out[oi] = float(F.cross_entropy(logits[li, s_off - 1 : n - 1], tgts, reduction="sum").item())
        return out

    @torch.no_grad()
    def mean_pooled_hidden(self, sequences: list[list[int]]) -> torch.Tensor:
        d = int(getattr(self.model.config, "hidden_size", 1024))
        feats = torch.zeros((len(sequences), d), dtype=torch.float32)
        for b0 in range(0, len(sequences), self.batch_size):
            batch = [s[: self.max_length] for s in sequences[b0 : b0 + self.batch_size]]
            x = torch.full(
                (len(batch), max(1, max(len(s) for s in batch))), int(self.tok.pad_token_id or 0), dtype=torch.long
            )
            for i, s in enumerate(batch):
                if s:
                    x[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            hs = self.model(input_ids=x.to(self.device), output_hidden_states=True).hidden_states[-1]
            for i, s in enumerate(batch):
                feats[b0 + i] = hs[i, : max(1, len(s))].float().mean(dim=0).cpu()
        return feats

    @torch.no_grad()
    def score_mc_loglikelihood(self, pairs: list[tuple[str, str]]) -> list[float]:
        scores: list[float] = []
        for prompt, cont in pairs:
            p_ids = self.encode_text(prompt) or [self.eos_id()]
            c_ids = self.encode_text(cont) or [self.eos_id()]
            full = (p_ids + c_ids)[-(self.max_length + 1) :]
            c_len = min(len(c_ids), max(1, len(full) - 1))
            scores.append(-self.sequence_nll([full], [len(full) - c_len])[0] / max(1, c_len))
        return scores

    @torch.no_grad()
    def generate_text(
        self, prompts: list[str], *, open_end_tag: str | None = None, max_new_tokens: int = 96
    ) -> list[str]:
        out: list[str] = []
        for p in prompts:
            ids = self.encode_open_span(p, open_end_tag) if open_end_tag else self.encode_text(p)
            x = torch.tensor([ids[-max(1, self.max_length - max_new_tokens) :]], dtype=torch.long, device=self.device)
            gen = self.model.generate(
                x, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=self.tok.pad_token_id
            )
            out.append(self.decode_ids(gen[0, x.shape[1] :].tolist()))
        return out


# --------------------------------------------------------------------------------------------
# Data access
# --------------------------------------------------------------------------------------------


def _load_dataset(cache_dir: Path, repo: str, subset: str | None = None) -> Any:
    """``datasets.load_dataset`` against ``<cache_dir>/datasets`` (offline if HF_DATASETS_OFFLINE=1)."""
    from datasets import load_dataset

    return load_dataset(repo, name=subset, cache_dir=str(Path(cache_dir) / "datasets"))


def _first_split(ds: Any, prefer: str | None = None) -> Any:
    if prefer is not None and prefer in ds:
        return ds[prefer]
    return ds[next(iter(ds.keys()))]


# --------------------------------------------------------------------------------------------
# Tier A: native sequence probes
# --------------------------------------------------------------------------------------------


def _encode_closed_span(backend: EvalBackend, kind: str, seq: str) -> list[int]:
    return backend.encode_text(f"[START_{kind}]{seq}[END_{kind}]")


def _score_real_vs_shuffled(
    backend: EvalBackend,
    records: list[tuple[str, str]],
    explicit_cuts: list[list[int]] | None = None,
    *,
    n_cuts: int = 5,
    max_seq_chars: int = 1024,
) -> dict[str, float]:
    """Protein NLL and next-residue accuracy on real sequences vs a residue-shuffled control."""
    vocab_map = backend.modality_vocab_ids("amino")
    allowed_ids = list(vocab_map.values())
    if not records or not allowed_ids:
        return {"n_items": 0.0}

    real_seqs: list[list[int]] = []
    shuf_seqs: list[list[int]] = []
    cuts_all: list[list[int]] = []
    n_chars: list[int] = []
    for rec_idx, (rec_id, raw_seq) in enumerate(records):
        seq = raw_seq.strip().upper()[: min(max_seq_chars, backend.max_length - 4)]
        if len(seq) < 40:
            continue
        rng = random.Random(_seed_from_str(rec_id))
        chars = list(seq)
        rng.shuffle(chars)
        shuf = "".join(chars)
        r_ids = _encode_closed_span(backend, "AMINO", seq)
        s_ids = _encode_closed_span(backend, "AMINO", shuf)
        # Only score sequences whose residue-to-token alignment is exactly 1:1.
        if len(r_ids) != len(seq) + 2 or len(s_ids) != len(shuf) + 2:
            continue
        cuts: list[int] = []
        if explicit_cuts is not None and rec_idx < len(explicit_cuts):
            cuts = sorted({c for c in explicit_cuts[rec_idx] if 0 < c < len(seq)})
        if not cuts:
            lo, hi = 30, len(seq) - 10
            if hi <= lo:
                continue
            cuts = sorted(rng.sample(range(lo, hi), min(n_cuts, hi - lo)))
        real_seqs.append(r_ids)
        shuf_seqs.append(s_ids)
        cuts_all.append([1 + c for c in cuts])  # +1 for the [START_AMINO] token
        n_chars.append(len(seq))
    if not real_seqs:
        return {"n_items": 0.0}

    r_res, r_nll = backend.score_cuts(real_seqs, cuts_all, allowed_ids)
    s_res, s_nll = backend.score_cuts(shuf_seqs, cuts_all, allowed_ids)
    r_flat = [x for sub in r_res for x in sub]
    s_flat = [x for sub in s_res for x in sub]
    acc_r = sum(bool(x["restricted_ok"]) for x in r_flat) / max(1, len(r_flat))
    acc_s = sum(bool(x["restricted_ok"]) for x in s_flat) / max(1, len(s_flat))
    tot = max(1, sum(n_chars))
    nll_r = sum(r_nll) / tot
    nll_s = sum(s_nll) / tot
    ln2 = math.log(2.0)
    return {
        "n_items": float(len(real_seqs)),
        "n_cuts": float(len(r_flat)),
        "aa20_acc_real": acc_r,
        "aa20_acc_shuf": acc_s,
        "aa20_acc_delta": acc_r - acc_s,
        "in_modality_rate": sum(bool(x["in_modality"]) for x in r_flat) / max(1, len(r_flat)),
        "bpr_real": nll_r / ln2,
        "bpr_shuf": nll_s / ln2,
        "bpr_gain_bits": (nll_s - nll_r) / ln2,
    }


def _load_protein_tsv(fp: Path, max_rows: int) -> tuple[list[tuple[str, str]], list[list[int]]]:
    recs: list[tuple[str, str]] = []
    cuts_list: list[list[int]] = []
    with fp.open("r", encoding="utf-8", errors="ignore") as f:
        for i, row in enumerate(csv.DictReader(f, delimiter="\t" if fp.suffix == ".tsv" else ",")):
            seq = row.get("sequence") or row.get("seq") or ""
            clean = "".join(c for c in seq.upper() if c in _STD_AA)
            if len(clean) < 40:
                continue
            rid = str(row.get("accession") or row.get("id") or f"{fp.name}:{i}")
            raw_cuts = str(row.get("cuts") or "").strip()
            recs.append((rid, clean))
            cuts_list.append([int(c) for c in raw_cuts.split(",") if c.strip().isdigit()])
            if len(recs) >= max_rows:
                break
    return recs, cuts_list


def eval_protein_probe(backend: EvalBackend, cache_dir: Path, *, max_per_slice: int = 200) -> dict[str, Any]:
    """LLM-bioseq-probe dark proteins: ``confirm_668`` (668 DUF proteins, 5 fixed cuts) + ``d_set``."""
    data_dir = Path(cache_dir) / "external" / "llm_bioseq_probe" / "data"
    slices = [
        ("confirm_668", data_dir / "confirm_sequences.tsv", max(668, max_per_slice)),
        ("dset_2026", data_dir / "d_set_sequences.tsv", max_per_slice),
    ]
    out: dict[str, Any] = {}
    for key, fp, cap in slices:
        if not fp.exists():
            out[key] = {"skipped": True, "reason": f"missing {fp}"}
            continue
        recs, cuts = _load_protein_tsv(fp, cap)
        out[key] = _score_real_vs_shuffled(backend, recs, cuts if any(cuts) else None)
    return out


@torch.no_grad()
def eval_protein_dms(backend: EvalBackend, cache_dir: Path, *, max_assays: int = 217) -> dict[str, Any]:
    """Zero-shot ProteinGym DMS: score(mut) = log p(mut aa) - log p(wt aa) at the mutated site."""
    pg_dir = Path(cache_dir) / "external" / "proteingym" / "DMS_substitutions"
    parquets = sorted(pg_dir.glob("*.parquet")) if pg_dir.exists() else []
    if not parquets:
        return {"skipped": True, "reason": f"No parquet shards under {pg_dir}"}
    import pyarrow.parquet as pq

    vocab_map = backend.modality_vocab_ids("amino")
    by_assay: dict[str, tuple[str, list[tuple[str, float]]]] = {}
    for fp in parquets:
        pf = pq.ParquetFile(fp)
        cols = [c for c in ("DMS_id", "target_seq", "mutant", "DMS_score") if c in set(pf.schema.names)]
        for batch in pf.iter_batches(batch_size=16384, columns=cols):
            for row in batch.to_pylist():
                mut = str(row.get("mutant") or "")
                if ":" in mut or len(mut) < 3:  # single substitutions only
                    continue
                assay = str(row.get("DMS_id") or "default")
                target = str(row.get("target_seq") or "").upper()
                if not target:
                    continue
                if assay not in by_assay:
                    if len(by_assay) >= max_assays:
                        continue
                    by_assay[assay] = (target, [])
                by_assay[assay][1].append((mut, float(row.get("DMS_score", 0.0))))

    rhos: list[float] = []
    for raw_wt, muts in by_assay.values():
        if len(muts) < 10:
            continue
        wt = raw_wt[: backend.max_length - 4]
        ids = _encode_closed_span(backend, "AMINO", wt)
        if len(ids) != len(wt) + 2:
            continue
        valid: list[tuple[int, str, str, float]] = []
        for m, sc in muts:
            try:
                p_i = int(m[1:-1]) - 1
            except ValueError:
                continue
            w_c, m_c = m[0].upper(), m[-1].upper()
            if 0 <= p_i < len(wt) and w_c in vocab_map and m_c in vocab_map:
                valid.append((p_i, w_c, m_c, sc))
        if len(valid) < 10:
            continue
        uniq_cuts = sorted({1 + p_i for p_i, *_ in valid})
        lps = backend.cut_logprobs(ids, uniq_cuts)
        cut_to_lp = {c: lps[k] for k, c in enumerate(uniq_cuts)}
        preds = [float(cut_to_lp[1 + p][vocab_map[m_c]] - cut_to_lp[1 + p][vocab_map[w_c]]) for p, w_c, m_c, _ in valid]
        rho = _spearman_rho(preds, [sc for *_, sc in valid])
        if not math.isnan(rho):
            rhos.append(rho)
    if not rhos:
        return {"skipped": True, "reason": "No valid DMS assays scored"}
    return {
        "skipped": False,
        "num_assays": len(rhos),
        "mean_spearman_rho": sum(rhos) / len(rhos),
        "median_spearman_rho": sorted(rhos)[len(rhos) // 2],
    }


def eval_dna_probe(
    backend: EvalBackend,
    cache_dir: Path,
    *,
    max_probe_train: int = 500,
    max_probe_test: int = 250,
    probe_seed: int | None = None,
) -> dict[str, Any]:
    """Linear-probe MCC on frozen mean-pooled features for Nucleotide Transformer downstream tasks."""
    try:
        ds = _load_dataset(cache_dir, "InstaDeepAI/nucleotide_transformer_downstream_tasks_revised")
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}

    wanted = set(NT_TASKS)
    buckets: dict[str, dict[tuple[str, int], list[dict[str, Any]]]] = {
        "train": defaultdict(list),
        "test": defaultdict(list),
    }
    caps = {"train": max_probe_train, "test": max_probe_test}
    for split in ("train", "test"):
        if split not in ds:
            continue
        for row in ds[split]:
            t = str(row.get("task", ""))
            if t not in wanted:
                continue
            try:
                cls = int(row.get("label", 0))
            except (TypeError, ValueError):
                cls = 0
            if len(buckets[split][(t, cls)]) < caps[split]:
                buckets[split][(t, cls)].append(row)
    by_task: dict[str, dict[str, list[dict[str, Any]]]] = {"train": defaultdict(list), "test": defaultdict(list)}
    for split in ("train", "test"):
        for (t, _cls), rows in sorted(buckets[split].items()):
            by_task[split][t].extend(rows)

    mccs: dict[str, float] = {}
    for t in [t for t in NT_TASKS if by_task["test"].get(t)]:
        tr = _stratified_sample_rows(by_task["train"].get(t, []), max_probe_train, _seed_from_str(f"tr_{t}"))
        te = _stratified_sample_rows(by_task["test"].get(t, []), max_probe_test, _seed_from_str(f"te_{t}"))
        if len(tr) < 20 or len(te) < 20:
            continue
        x_tr = backend.mean_pooled_hidden([_encode_closed_span(backend, "DNA", str(r["sequence"]).upper()) for r in tr])
        x_te = backend.mean_pooled_hidden([_encode_closed_span(backend, "DNA", str(r["sequence"]).upper()) for r in te])
        mccs[t] = _fit_linear_probe_mcc(
            x_tr, [int(r["label"]) for r in tr], x_te, [int(r["label"]) for r in te], seed=probe_seed
        )
    return {"linear_probe_tasks": mccs, "linear_probe_macro_mcc": (sum(mccs.values()) / len(mccs)) if mccs else 0.0}


def _smiles_completion_scores(mols: list[str], gens: list[str], *, tagged: bool) -> dict[str, float | None]:
    """Score ``gold[:half] + completion`` with RDKit (if installed) and a bracket-balance heuristic."""
    try:
        from rdkit import Chem, DataStructs, RDLogger
        from rdkit.Chem import AllChem

        RDLogger.DisableLog("rdApp.*")
    except ImportError:
        Chem = None

    n_valid = 0
    n_balanced = 0
    tanimotos: list[float] = []
    for gold, g in zip(mols, gens):
        if tagged:
            body = g.split("[END_SMILES]", 1)[0]
            if "[END_SMILES]" not in g:
                body = body.split()[0] if body.split() else ""
        else:
            body = re.split(r"\s+", g, maxsplit=1)[0]
        cand = (gold[: len(gold) // 2] + body).strip()
        if cand and cand.count("(") == cand.count(")") and cand.count("[") == cand.count("]"):
            n_balanced += 1
        if Chem is not None:
            m_pred = Chem.MolFromSmiles(cand)
            if m_pred is not None:
                n_valid += 1
                m_gold = Chem.MolFromSmiles(gold)
                if m_gold is not None:
                    fp1 = AllChem.GetMorganFingerprintAsBitVect(m_pred, 2, nBits=2048)
                    fp2 = AllChem.GetMorganFingerprintAsBitVect(m_gold, 2, nBits=2048)
                    tanimotos.append(float(DataStructs.TanimotoSimilarity(fp1, fp2)))
    n = max(1, len(mols))
    return {
        "rdkit_validity_rate": (n_valid / n) if Chem is not None else None,
        "bracket_balance_rate": n_balanced / n,
        "tanimoto_to_gold": (sum(tanimotos) / len(tanimotos)) if tanimotos else None,
    }


def eval_smiles_completion(
    backend: EvalBackend, cache_dir: Path, *, max_mols: int = 200, n_prompts: int = 80
) -> dict[str, Any]:
    """Complete the second half of ChEBI-20 test molecules (last ``max_mols``; first ``n_prompts``)."""
    try:
        ds = _load_dataset(cache_dir, "jablonkagroup/chebi_20", subset="raw_data")
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}
    split = ds["test"] if "test" in ds and len(ds["test"]) >= 50 else _first_split(ds)
    rows = list(split)
    mols = [s for r in rows[-max_mols:] if len(s := str(r.get("SMILES") or r.get("smiles") or "").strip()) >= 8]
    mols = mols[:n_prompts]
    if not mols:
        return {"n_mols": 0}
    tagged = backend.generate_text(
        [f"[START_SMILES]{s[: len(s) // 2]}" for s in mols], open_end_tag="[END_SMILES]", max_new_tokens=96
    )
    plain = backend.generate_text([f"SMILES: {s[: len(s) // 2]}" for s in mols], max_new_tokens=96)
    return {
        "n_mols": len(mols),
        "tagged": _smiles_completion_scores(mols, tagged, tagged=True),
        "plain": _smiles_completion_scores(mols, plain, tagged=False),
    }


# --------------------------------------------------------------------------------------------
# Tier B: multiple-choice knowledge benchmarks (base prompt, length-normalised log-likelihood)
# --------------------------------------------------------------------------------------------


def _eval_mcq_records(backend: EvalBackend, records: list[tuple[str, list[str], int]]) -> float:
    """Accuracy of argmax mean-token log p(" {choice}" | "Question: {q}\\nAnswer:")."""
    if not records:
        return 0.0
    pairs: list[tuple[str, str]] = []
    for q, choices, _gold in records:
        prompt = f"Question: {q}\nAnswer:"
        pairs.extend((prompt, f" {ch}") for ch in choices)
    scores = backend.score_mc_loglikelihood(pairs)
    off = 0
    hits = 0
    for _q, choices, gold in records:
        sub = scores[off : off + len(choices)]
        off += len(choices)
        if sub and max(range(len(sub)), key=lambda k: sub[k]) == gold:
            hits += 1
    return hits / len(records)


def eval_chembench(backend: EvalBackend, cache_dir: Path, *, max_per_subset: int = 120) -> dict[str, Any]:
    """ChemBench, multiple-choice items among the first ``max_per_subset`` examples of each subset."""
    scores: dict[str, float] = {}
    n_items: dict[str, int] = {}
    for sub in CHEMBENCH_SUBSETS:
        try:
            ds = _load_dataset(cache_dir, "jablonkagroup/ChemBench", subset=sub)
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] ChemBench {sub} skipped: {exc}", flush=True)
            continue
        examples: list[dict[str, Any]] = []
        for row in _first_split(ds):
            examples.extend(row["examples"] if isinstance(row.get("examples"), list) else [row])
        mcqs: list[tuple[str, list[str], int]] = []
        seen = 0
        for ex in examples:
            q = str(ex.get("input") or ex.get("question") or "").strip()
            ts = ex.get("target_scores")
            if isinstance(ts, str) and ts.strip().startswith("{"):
                try:
                    ts = json.loads(ts)
                except json.JSONDecodeError:
                    ts = None
            if isinstance(ts, dict) and len(ts) >= 2 and q:
                choices = [str(k) for k in ts]
                vals = [float(v) for v in ts.values()]
                mcqs.append((q, choices, max(range(len(choices)), key=lambda k: vals[k])))
                seen += 1
            elif ex.get("target") is not None and q:
                seen += 1  # numeric item: counts towards the cap but is not scored
            if seen >= max_per_subset:
                break
        if mcqs:
            scores[sub] = _eval_mcq_records(backend, mcqs)
            n_items[sub] = len(mcqs)
    return {"subsets": scores, "n_items": n_items, "macro_acc": (sum(scores.values()) / len(scores)) if scores else 0.0}


def _wrap_bio_tags(text: str) -> str:
    return _INLINE_BIO_AA_RE.sub(r"[START_AMINO]\1[END_AMINO]", _INLINE_BIO_DNA_RE.sub(r"[START_DNA]\1[END_DNA]", text))


def eval_lab_bench(backend: EvalBackend, cache_dir: Path, *, max_per_subset: int = 120) -> dict[str, Any]:
    """LAB-Bench text subsets; inline DNA/protein runs (>=24 chars) are wrapped in modality tags."""
    scores: dict[str, float] = {}
    for sub in LAB_BENCH_SUBSETS:
        try:
            ds = _load_dataset(cache_dir, "futurehouse/lab-bench", subset=sub)
        except Exception as exc:  # noqa: BLE001
            print(f"[WARN] LAB-Bench {sub} skipped: {exc}", flush=True)
            continue
        mcqs: list[tuple[str, list[str], int]] = []
        for i, row in enumerate(_first_split(ds)):
            if len(mcqs) >= max_per_subset:
                break
            q = str(row.get("question") or "").strip()
            ideal = str(row.get("ideal") or "").strip()
            dists = row.get("distractors") or []
            if not q or not ideal or not isinstance(dists, list) or not dists:
                continue
            q = _wrap_bio_tags(q)
            opts = [ideal] + [str(d) for d in dists]
            perm = list(range(len(opts)))
            random.Random(_seed_from_str(f"{sub}_{i}_{q[:32]}")).shuffle(perm)
            mcqs.append((q, [opts[j] for j in perm], perm.index(0)))
        if mcqs:
            scores[sub] = _eval_mcq_records(backend, mcqs)
    return {"subsets": scores, "macro_acc": (sum(scores.values()) / len(scores)) if scores else 0.0}


def eval_biomed_qa(backend: EvalBackend, cache_dir: Path, *, max_per_task: int = 200) -> dict[str, Any]:
    """PubMedQA (pqa_labeled, yes/no/maybe with abstract) and SciQ (4-way) on the first items."""
    out: dict[str, Any] = {}
    try:
        split = _first_split(_load_dataset(cache_dir, "qiaojin/PubMedQA", subset="pqa_labeled"))
        choices = ["yes", "no", "maybe"]
        mcqs: list[tuple[str, list[str], int]] = []
        for i, row in enumerate(split):
            if i >= max_per_task:
                break
            ans = str(row.get("final_decision", "")).lower().strip()
            if ans not in choices:
                continue
            ctx = row.get("context", {})
            ctx_str = " ".join(str(c) for c in (ctx.get("contexts", []) if isinstance(ctx, dict) else []))[:1500]
            prompt = f"Abstract: {ctx_str}\n\nQuestion: {row['question']}\nDecision (yes, no, or maybe):"
            mcqs.append((prompt, choices, choices.index(ans)))
        out["pubmedqa_acc"] = _eval_mcq_records(backend, mcqs)
        out["pubmedqa_n"] = len(mcqs)
    except Exception as exc:  # noqa: BLE001
        out["pubmedqa_error"] = str(exc)

    try:
        split = _first_split(_load_dataset(cache_dir, "allenai/sciq"), prefer="test")
        mcqs = []
        for i, row in enumerate(split):
            if i >= max_per_task:
                break
            opts = [str(row[k]) for k in ("correct_answer", "distractor1", "distractor2", "distractor3")]
            perm = [0, 1, 2, 3]
            random.Random(_seed_from_str(f"sciq_{i}")).shuffle(perm)
            mcqs.append((str(row["question"]), [opts[j] for j in perm], perm.index(0)))
        out["sciq_acc"] = _eval_mcq_records(backend, mcqs)
        out["sciq_n"] = len(mcqs)
    except Exception as exc:  # noqa: BLE001
        out["sciq_error"] = str(exc)
    return out


# --------------------------------------------------------------------------------------------
# Suite, table, CLI
# --------------------------------------------------------------------------------------------


def run_suite(
    backend: EvalBackend,
    cache_dir: Path,
    *,
    tasks: tuple[str, ...] | list[str] = ALL_TASKS,
    max_per_task: int = 200,
    probe_seed: int | None = None,
) -> dict[str, Any]:
    """Run the selected probes in a fixed order (the order matters only for the unseeded DNA probe)."""
    t0 = time.perf_counter()
    cap = min(120, max_per_task)
    runners = {
        "protein_probe": lambda: eval_protein_probe(backend, cache_dir, max_per_slice=max_per_task),
        "protein_dms": lambda: eval_protein_dms(backend, cache_dir),
        "dna_probe": lambda: eval_dna_probe(backend, cache_dir, probe_seed=probe_seed),
        "smiles": lambda: eval_smiles_completion(backend, cache_dir, max_mols=max_per_task),
        "chembench": lambda: eval_chembench(backend, cache_dir, max_per_subset=cap),
        "lab_bench": lambda: eval_lab_bench(backend, cache_dir, max_per_subset=cap),
        "biomed_qa": lambda: eval_biomed_qa(backend, cache_dir, max_per_task=max_per_task),
    }
    results: dict[str, Any] = {}
    for name in ALL_TASKS:
        if name in tasks:
            t_task = time.perf_counter()
            results[name] = runners[name]()
            print(f"[{backend.name}] {name} done in {time.perf_counter() - t_task:.1f}s", flush=True)
    return {
        "meta": {
            "model": backend.name,
            "step": backend.step,
            "prompt_style": "base",
            "max_per_task": max_per_task,
            "probe_seed": probe_seed,
            "torch": torch.__version__,
            "wall_s": round(time.perf_counter() - t0, 2),
        },
        **results,
    }


def _dig(d: Any, *keys: str) -> Any:
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


TABLE_COLUMNS: list[tuple[str, tuple[str, ...]]] = [
    ("Protein bits", ("protein_probe", "confirm_668", "bpr_gain_bits")),
    ("DMS ρ", ("protein_dms", "mean_spearman_rho")),
    ("DNA MCC", ("dna_probe", "linear_probe_macro_mcc")),
    ("SMILES RDKit", ("smiles", "tagged", "rdkit_validity_rate")),
    ("SMILES balanced", ("smiles", "tagged", "bracket_balance_rate")),
    ("PlainSMI RDKit", ("smiles", "plain", "rdkit_validity_rate")),
    ("PlainSMI balanced", ("smiles", "plain", "bracket_balance_rate")),
    ("ChemBench", ("chembench", "macro_acc")),
    ("LAB-Bench", ("lab_bench", "macro_acc")),
    ("PubMedQA", ("biomed_qa", "pubmedqa_acc")),
    ("SciQ", ("biomed_qa", "sciq_acc")),
]


def format_comparison_table(reports: list[dict[str, Any]]) -> str:
    lines = [
        "| Model | " + " | ".join(h for h, _ in TABLE_COLUMNS) + " |",
        "|---|" + "---:|" * len(TABLE_COLUMNS),
    ]
    for rep in reports:
        cells = [f"{v:.4f}" if isinstance(v := _dig(rep, *path), (int, float)) else "—" for _, path in TABLE_COLUMNS]
        lines.append(f"| `{rep['meta']['model']}` | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Zero-shot scientific probes (FemtoScience vs Galactica)")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--ckpt", type=Path, help="FemtoScience .pt checkpoint or release directory")
    src.add_argument("--hf-model", type=str, help="Hugging Face causal LM id or path (e.g. facebook/galactica-1.3b)")
    src.add_argument("--compare", type=Path, nargs="+", help="Print a table from existing report JSONs")
    parser.add_argument("--tokenizer", type=Path, default=None, help="Tokenizer dir (default: --ckpt if a dir)")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(os.environ["FEMTOSCIENCE_EVAL_CACHE"]) if os.environ.get("FEMTOSCIENCE_EVAL_CACHE") else None,
        help="Benchmark cache (datasets/, external/, hf/); default $FEMTOSCIENCE_EVAL_CACHE",
    )
    parser.add_argument("--tasks", nargs="+", choices=ALL_TASKS, default=list(ALL_TASKS))
    parser.add_argument("--max-per-task", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--probe-seed", type=int, default=None, help="Seed the DNA linear-probe init (default: unseeded)"
    )
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    if args.compare:
        print(format_comparison_table([json.loads(p.read_text()) for p in args.compare if p.exists()]))
        return
    if args.cache_dir is None:
        parser.error("--cache-dir (or FEMTOSCIENCE_EVAL_CACHE) is required")
    # Galactica weights live in <cache>/hf unless HF_HOME is already set.
    os.environ.setdefault("HF_HOME", str(args.cache_dir / "hf"))

    if args.ckpt is not None:
        backend: EvalBackend = FemtoScienceBackend(
            args.ckpt, args.tokenizer, device=args.device, batch_size=args.batch_size
        )
    else:
        backend = HFCausalLMBackend(args.hf_model, device=args.device, batch_size=args.batch_size)

    report = run_suite(
        backend, args.cache_dir, tasks=args.tasks, max_per_task=args.max_per_task, probe_seed=args.probe_seed
    )
    print(format_comparison_table([report]), flush=True)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
