"""Modality-aware scientific & agentic tokenizer built on HuggingFace tokenizers."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections.abc import Iterable
from pathlib import Path

from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split

BOS_TOKEN = "<|bos|>"
EOS_TOKEN = "<|eos|>"
PAD_TOKEN = "<|pad|>"

SPECIAL_TOKENS: list[str] = [
    BOS_TOKEN,
    EOS_TOKEN,
    PAD_TOKEN,
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|think|>",
    "<|/think|>",
    "<|tool_call|>",
    "<|/tool_call|>",
    "<|tool_response|>",
    "<|/tool_response|>",
    "<|code_exec|>",
    "<|/code_exec|>",
    "[START_SMILES]",
    "[END_SMILES]",
    "[START_SELFIES]",
    "[END_SELFIES]",
    "[START_IUPAC]",
    "[END_IUPAC]",
    "[START_AMINO]",
    "[END_AMINO]",
    "[START_DNA]",
    "[END_DNA]",
    "[START_REF]",
    "[END_REF]",
    *[f"<|reserved_{i}|>" for i in range(32)],
]

AMINO_TOKENS: list[str] = [f"[AA:{c}]" for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ*"]
DNA_TOKENS: list[str] = [f"[DNA:{c}]" for c in "ACGTUN"]

_COMMON_SMILES_SYMBOLS: list[str] = [
    "C", "c", "N", "n", "O", "o", "S", "s", "P", "p", "F", "Cl", "Br", "I", "B", "b", "Si", "Se",
    "(", ")", "[", "]", "=", "#", "-", "+", "\\", "/", ":", "~", "@", "@@", ".", "*", "?",
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "%10", "%11", "%12", "%13", "%14", "%15", "%16", "%17", "%18", "%19",
    "[nH]", "[NH]", "[NH2+]", "[NH3+]", "[NH+]", "[N+]", "[N-]", "[n+]",
    "[O-]", "[O+]", "[OH]", "[S+]", "[S-]", "[P+]",
    "[C@H]", "[C@@H]", "[C@]", "[C@@]", "[cH]", "[CH]", "[CH2]", "[CH3]",
    "[H]", "[Na+]", "[K+]", "[Ca+2]", "[Mg+2]", "[Fe+2]", "[Fe+3]", "[Zn+2]",
    "[Cl-]", "[Br-]", "[F-]", "[I-]",
]
SMILES_TOKENS: list[str] = [f"[SMI:{sym}]" for sym in _COMMON_SMILES_SYMBOLS]

_COMMON_SELFIES_SYMBOLS: list[str] = [
    "[C]", "[=C]", "[#C]", "[N]", "[=N]", "[#N]", "[O]", "[=O]", "[S]", "[=S]",
    "[P]", "[=P]", "[F]", "[Cl]", "[Br]", "[I]", "[B]", "[Si]", "[H]", "[#Branch1]",
    "[Branch1]", "[Branch2]", "[Branch3]", "[=Branch1]", "[=Branch2]", "[=Branch3]",
    "[Ring1]", "[Ring2]", "[Ring3]", "[=Ring1]", "[=Ring2]", "[#Ring1]",
    "[C@H1]", "[C@@H1]", "[C@]", "[C@@]", "[NH1]", "[NH2+1]", "[NH3+1]", "[N+1]", "[N-1]",
    "[O-1]", "[OH0]", "[S+1]", "[S-1]", "[P+1]", "[CH0]", "[CH1]", "[CH2]", "[=CH1]",
    "[=N+1]", "[=O+1]", "[C+1]", "[C-1]", "[B-1]", "[Fe]", "[Zn]", "[Mg]", "[Ca]", "[Na]",
    "[K]", "[Cl-1]", "[Br-1]", "[F-1]", "[I-1]", "[=C-1]", "[=N-1]", "[#C-1]", "[S@@]", "[S@]",
    "[P@@]", "[P@]", "[nop]", ".",
]
SELFIES_TOKENS: list[str] = [f"[SF:{sym}]" for sym in _COMMON_SELFIES_SYMBOLS]

ATOMIC_MODALITY_ENTRIES: list[tuple[str, str]] = (
    [(f"[AA:{c}]", c) for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ*"]
    + [(f"[DNA:{c}]", c) for c in "ACGTUN"]
    + [(f"[SMI:{sym}]", sym) for sym in _COMMON_SMILES_SYMBOLS]
    + [(f"[SF:{sym}]", sym) for sym in _COMMON_SELFIES_SYMBOLS]
)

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


class FemtoScienceTokenizer:
    """Fast scientific + agentic tokenizer with exact lossless roundtrip across modalities."""

    def __init__(self, tok: Tokenizer, mode: str = "modality_aware") -> None:
        if mode not in {"modality_aware", "plain_bpe"}:
            raise ValueError(f"Unsupported tokenizer mode: {mode}")
        self._tok = tok
        self.mode = mode
        self.vocab_size = tok.get_vocab_size()
        self.bos_id = tok.token_to_id(BOS_TOKEN)
        self.eos_id = tok.token_to_id(EOS_TOKEN)
        self.pad_id = tok.token_to_id(PAD_TOKEN)
        self._special_id_map: dict[str, int] = {
            t: tid for t in SPECIAL_TOKENS if (tid := tok.token_to_id(t)) is not None
        }
        self._special_ids: set[int] = set(self._special_id_map.values())

        self._atomic_str_to_id: dict[str, int] = {}
        self._atomic_id_to_literal: dict[int, str] = {}
        if mode == "modality_aware":
            for tok_str, literal in ATOMIC_MODALITY_ENTRIES:
                tid = tok.token_to_id(tok_str)
                if tid is not None:
                    self._atomic_str_to_id[tok_str] = tid
                    self._atomic_id_to_literal[tid] = literal

    @classmethod
    def train(
        cls,
        text_iterator: Iterable[str],
        *,
        vocab_size: int = 65536,
        mode: str = "modality_aware",
        min_frequency: int = 2,
    ) -> FemtoScienceTokenizer:
        if mode not in {"modality_aware", "plain_bpe"}:
            raise ValueError(f"Unsupported tokenizer mode: {mode}")
        atomic_tokens = [tok for tok, _ in ATOMIC_MODALITY_ENTRIES] if mode == "modality_aware" else []
        reserved_count = len(SPECIAL_TOKENS) + len(atomic_tokens)
        if vocab_size <= reserved_count + 256:
            raise ValueError(
                f"vocab_size={vocab_size} too small; must exceed {reserved_count + 256}"
            )
        bpe_vocab_size = vocab_size - reserved_count

        tok = Tokenizer(models.BPE(byte_fallback=False))
        tok.pre_tokenizer = Sequence(
            [
                Split(Regex(r"\d"), behavior="isolated"),
                ByteLevel(add_prefix_space=False, use_regex=True),
            ]
        )
        tok.decoder = decoders.ByteLevel(add_prefix_space=False)

        trainer = trainers.BpeTrainer(
            vocab_size=bpe_vocab_size,
            min_frequency=min_frequency,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        tok.train_from_iterator(text_iterator, trainer=trainer)

        tok.add_special_tokens([AddedToken(t, special=True) for t in SPECIAL_TOKENS])
        if atomic_tokens:
            # Marked special=True so raw prose never accidentally triggers atomic token substitution
            # outside explicit modality span encoding, while decode() keeps them unless stripped.
            tok.add_special_tokens([AddedToken(t, special=True) for t in atomic_tokens])

        # Pad to exact target vocab_size (important for small smoke tests and uint16 alignment).
        cur = tok.get_vocab_size()
        if cur < vocab_size:
            extras = [AddedToken(f"<|extra_{i}|>", special=True) for i in range(vocab_size - cur)]
            tok.add_special_tokens(extras)

        return cls(tok, mode=mode)

    def _encode_bpe(self, text: str) -> list[int]:
        if not text:
            return []
        return self._tok.encode(text, add_special_tokens=False).ids

    def _encode_span_body(self, kind: str, body: str) -> list[int]:
        if not body:
            return []
        if kind == "AMINO":
            ids: list[int] = []
            for ch in body:
                tid = self._atomic_str_to_id.get(f"[AA:{ch}]")
                if tid is not None:
                    ids.append(tid)
                else:
                    ids.extend(self._encode_bpe(ch))
            return ids

        if kind == "DNA":
            ids = []
            for ch in body:
                tid = self._atomic_str_to_id.get(f"[DNA:{ch}]")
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
                if tid is not None:
                    ids.append(tid)
                else:
                    ids.extend(self._encode_bpe(sym))
                pos = m.end()
            if pos < len(body):
                ids.extend(self._encode_bpe(body[pos:]))
            return ids

        if kind == "SELFIES":
            ids = []
            for m in _SELFIES_TOKEN_RE.finditer(body):
                sym = m.group(0)
                tid = self._atomic_str_to_id.get(f"[SF:{sym}]")
                if tid is not None:
                    ids.append(tid)
                else:
                    ids.extend(self._encode_bpe(sym))
            return ids

        return self._encode_bpe(body)

    def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        ids: list[int] = [self.bos_id] if add_bos else []
        if self.mode == "plain_bpe":
            ids.extend(self._encode_bpe(text))
        else:
            pos = 0
            for m in _SPAN_RE.finditer(text):
                if m.start() > pos:
                    ids.extend(self._encode_bpe(text[pos : m.start()]))
                span = m.group(0)
                if span.startswith("[START_SMILES]"):
                    kind, start_tag, end_tag = "SMILES", "[START_SMILES]", "[END_SMILES]"
                elif span.startswith("[START_SELFIES]"):
                    kind, start_tag, end_tag = "SELFIES", "[START_SELFIES]", "[END_SELFIES]"
                elif span.startswith("[START_AMINO]"):
                    kind, start_tag, end_tag = "AMINO", "[START_AMINO]", "[END_AMINO]"
                else:
                    kind, start_tag, end_tag = "DNA", "[START_DNA]", "[END_DNA]"

                body = span[len(start_tag) : len(span) - len(end_tag)]
                ids.append(self._special_id_map[start_tag])
                ids.extend(self._encode_span_body(kind, body))
                ids.append(self._special_id_map[end_tag])
                pos = m.end()

            if pos < len(text):
                ids.extend(self._encode_bpe(text[pos:]))

        if add_eos:
            ids.append(self.eos_id)
        return ids

    def encode_open_span(self, text: str, end_tag: str) -> list[int]:
        """Encode text ending inside an unclosed modality span so atomic tokens are still used."""
        if self.mode == "modality_aware" and end_tag in self._special_id_map:
            end_id = self._special_id_map[end_tag]
            ids = self.encode(text + end_tag, add_bos=False, add_eos=False)
            if not ids or ids[-1] != end_id:
                raise ValueError(f"Expected trailing {end_tag!r} when encoding open span")
            return ids[:-1]
        return self.encode(text, add_bos=False, add_eos=False)

    def encode_batch(
        self, texts: list[str], *, add_bos: bool = False, add_eos: bool = False
    ) -> list[list[int]]:
        """Parallelize BPE encoding across non-span docs while preserving span semantics."""
        if not texts:
            return []
        prefix = [self.bos_id] if add_bos else []
        suffix = [self.eos_id] if add_eos else []

        if self.mode == "plain_bpe":
            encoded = [enc.ids for enc in self._tok.encode_batch(texts, add_special_tokens=False)]
        else:
            encoded: list[list[int]] = [[] for _ in texts]
            plain_idx: list[int] = []
            plain_texts: list[str] = []
            for i, text in enumerate(texts):
                if _SPAN_RE.search(text) is None:
                    plain_idx.append(i)
                    plain_texts.append(text)
                else:
                    encoded[i] = self.encode(text, add_bos=False, add_eos=False)
            if plain_texts:
                batch_out = self._tok.encode_batch(plain_texts, add_special_tokens=False)
                for idx, enc in zip(plain_idx, batch_out):
                    encoded[idx] = enc.ids

        if not prefix and not suffix:
            return encoded
        return [prefix + seq + suffix for seq in encoded]

    def decode(self, ids: list[int], *, skip_special_tokens: bool = False) -> str:
        out_parts: list[str] = []
        buf: list[int] = []

        def _flush() -> None:
            if not buf:
                return
            out_parts.append(self._tok.decode(buf, skip_special_tokens=False))
            buf.clear()

        for tid in ids:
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

    def content_hash(self) -> str:
        raw = self._tok.to_str().encode("utf-8")
        return hashlib.sha256(f"{self.mode}:".encode() + raw).hexdigest()[:16]

    def save(self, save_dir: str | Path) -> Path:
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        self._tok.save(str(save_path / "tokenizer.json"))
        meta = {
            "mode": self.mode,
            "vocab_size": self.vocab_size,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "pad_id": self.pad_id,
            "hash": self.content_hash(),
        }
        (save_path / "femtoscience_meta.json").write_text(json.dumps(meta, indent=2))
        return save_path

    @classmethod
    def load(cls, save_dir: str | Path) -> FemtoScienceTokenizer:
        save_path = Path(save_dir)
        tok = Tokenizer.from_file(str(save_path / "tokenizer.json"))
        meta_file = save_path / "femtoscience_meta.json"
        if not meta_file.exists():  # tokenizers saved before the FemtoScience rename
            meta_file = save_path / "scigal_meta.json"
        mode = "modality_aware"
        if meta_file.exists():
            mode = json.loads(meta_file.read_text()).get("mode", mode)
        return cls(tok, mode=mode)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FemtoScience tokenizer from text/jsonl files")
    sub = parser.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train", help="Train a tokenizer")
    tr.add_argument("--inputs", nargs="+", required=True, help="Paths to .txt or .jsonl files")
    tr.add_argument("--out-dir", required=True, help="Directory to save tokenizer")
    tr.add_argument("--vocab-size", type=int, default=65536)
    tr.add_argument("--mode", choices=["modality_aware", "plain_bpe"], default="modality_aware")
    tr.add_argument("--max-docs", type=int, default=200_000)

    args = parser.parse_args()
    if args.cmd == "train":
        def _iter_docs() -> Iterable[str]:
            seen = 0
            for fp in args.inputs:
                path = Path(fp)
                with path.open("r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        if seen >= args.max_docs:
                            return
                        line = line.strip()
                        if not line:
                            continue
                        if path.suffix == ".jsonl":
                            obj = json.loads(line)
                            txt = obj.get("text") or obj.get("content") or ""
                        else:
                            txt = line
                        if txt:
                            seen += 1
                            yield txt

        tok = FemtoScienceTokenizer.train(_iter_docs(), vocab_size=args.vocab_size, mode=args.mode)
        out = tok.save(args.out_dir)
        print(f"Saved {tok.mode} tokenizer (vocab={tok.vocab_size}, hash={tok.content_hash()}) -> {out}")


if __name__ == "__main__":
    main()
