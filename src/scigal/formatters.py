"""Canonical multi-modal and agentic formatters for scientific pretraining."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_BRACKET_CITE_RE = re.compile(r"\[(\d+(?:\s*[-,–]\s*\d+)*)\]")
_VALID_AA = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZ*")
_VALID_DNA = frozenset("ACGTUN")

_TAG_REWRITES: tuple[tuple[str, str], ...] = (
    ("<|system_start|>", "<|im_start|>system\n"),
    ("<|user_start|>", "<|im_start|>user\n"),
    ("<|assistant_start|>", "<|im_start|>assistant\n"),
    ("<|system_end|>", "<|im_end|>\n"),
    ("<|user_end|>", "<|im_end|>\n"),
    ("<|assistant_end|>", "<|im_end|>\n"),
    ("<|tool_start|>", "<|tool_call|>"),
    ("<|tool_end|>", "<|/tool_call|>"),
    ("<|output_start|>", "<|tool_response|>"),
    ("<|output_end|>", "<|/tool_response|>"),
    ("<|python_start|>", "<|code_exec|>"),
    ("<|python_end|>", "<|/code_exec|>"),
    ("<think>", "<|think|>"),
    ("</think>", "<|/think|>"),
)
_INLINE_SMILES_RE = re.compile(r"\b(SMILES of )([^\s,;]+)")
_INLINE_SELFIES_RE = re.compile(r"\b(SELFIES of )([^\s,;]+)")


def _normalize_special_tags(text: str) -> str:
    for old, new in _TAG_REWRITES:
        if old in text:
            text = text.replace(old, new)
    return text


def _as_text(val: Any) -> str:
    """Safely convert str / dict / list values from heterogeneous HF schemas into clean text."""
    if val is None:
        return ""
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, dict):
        if isinstance(val.get("name"), str) and val["name"].strip():
            return val["name"].strip()
        parts = [txt for v in val.values() if (txt := _as_text(v))]
        return "; ".join(parts)
    if isinstance(val, list):
        parts = [txt for v in val if (txt := _as_text(v))]
        return ", ".join(parts)
    return str(val).strip()


def _clean_text(text: str) -> str:
    text = _CONTROL_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _normalize_special_tags(text)
    return _MULTI_NEWLINE_RE.sub("\n\n", text).strip()


def passes_quality_filter(
    text: str,
    *,
    domain: str = "general",
    min_chars: int = 32,
    max_chars: int = 2_000_000,
) -> bool:
    """Lightweight quality check that respects dense symbolic/bio sequences."""
    if not text or len(text) < min_chars or len(text) > max_chars:
        return False
    if "\ufffd" in text and text.count("\ufffd") > max(4, len(text) // 100):
        return False
    if domain in {"proteins", "dna"}:
        return True
    sample = text[:4096]
    if len(sample) >= 64:
        top_freq = max(sample.count(ch) for ch in set(sample[:256]))
        if top_freq / len(sample) > 0.65:
            return False
    return True


def format_paper(
    *,
    title: str | None = None,
    abstract: str | None = None,
    body: str | None = None,
    text: str | None = None,
    references: list[str] | dict[str, str] | None = None,
    normalize_citations: bool = True,
) -> str | None:
    """Format an academic paper with optional [START_REF]...[END_REF] citation normalization."""
    parts: list[str] = []
    if title:
        parts.append(f"# {title.strip()}")
    if abstract:
        parts.append(f"Abstract: {abstract.strip()}")
    content = body or text or ""
    if content:
        if normalize_citations and isinstance(references, dict):

            def _sub_ref(match: re.Match[str]) -> str:
                key = match.group(1).strip()
                resolved = references.get(key)
                return f"[START_REF]{resolved}[END_REF]" if resolved else f"[START_REF]{key}[END_REF]"

            content = _BRACKET_CITE_RE.sub(_sub_ref, content)
        elif normalize_citations and "[START_REF]" not in content and references is not None:
            content = _BRACKET_CITE_RE.sub(r"[START_REF]\1[END_REF]", content)
        parts.append(content.strip())
    if isinstance(references, list) and references:
        refs = "\n".join(f"[START_REF]{r.strip()}[END_REF]" for r in references if str(r).strip())
        if refs:
            parts.append("References:\n" + refs)
    out = _clean_text("\n\n".join(parts))
    return out if passes_quality_filter(out, domain="papers") else None


def format_chemistry(
    *,
    smiles: str | None = None,
    selfies: str | None = None,
    iupac: str | None = None,
    properties: dict[str, Any] | None = None,
    text: str | None = None,
) -> str | None:
    """Format chemical entities with modality boundary tokens."""
    parts: list[str] = []
    if smiles:
        parts.append(f"[START_SMILES]{smiles.strip()}[END_SMILES]")
    if selfies:
        parts.append(f"[START_SELFIES]{selfies.strip()}[END_SELFIES]")
    if iupac:
        parts.append(f"[START_IUPAC]{iupac.strip()}[END_IUPAC]")
    if properties:
        prop_lines = [f"{k}: {v}" for k, v in properties.items() if v is not None and str(v).strip()]
        if prop_lines:
            parts.append("Properties:\n" + "\n".join(prop_lines))
    if text:
        parts.append(text.strip())
    out = _clean_text("\n".join(parts))
    return out if passes_quality_filter(out, domain="chemistry", min_chars=12) else None


def format_protein(
    sequence: str,
    *,
    name: Any = None,
    organism: Any = None,
    function: Any = None,
    domains: Any = None,
) -> str | None:
    """Format a protein sequence with bidirectional sequence<->annotation ordering."""
    cleaned_seq = "".join(ch for ch in sequence.upper() if ch in _VALID_AA)
    if len(cleaned_seq) < 10:
        return None
    seq_block = f"[START_AMINO]{cleaned_seq}[END_AMINO]"

    meta_lines: list[str] = []
    if name_str := _as_text(name):
        meta_lines.append(f"Protein: {name_str}")
    if org_str := _as_text(organism):
        meta_lines.append(f"Organism: {org_str}")
    if (dom_str := _as_text(domains)) and dom_str != "[]":
        meta_lines.append(f"Domains: {dom_str}")
    if func_str := _as_text(function):
        meta_lines.append(f"Function: {func_str}")

    if not meta_lines:
        return seq_block

    meta_block = "\n".join(meta_lines)
    # Deterministic hash flips order so the model learns both seq->text and text->seq.
    seq_first = (hashlib.blake2b(cleaned_seq.encode(), digest_size=1).digest()[0] & 1) == 0
    out = f"{seq_block}\n{meta_block}" if seq_first else f"{meta_block}\n{seq_block}"
    return _clean_text(out)


def format_dna_chunks(
    sequence: str,
    *,
    metadata: str | None = None,
    max_chunk_bp: int = 4096,
    overlap_bp: int = 128,
) -> list[str]:
    """Clean and chunk a DNA/RNA sequence into [START_DNA]...[END_DNA] blocks."""
    cleaned = "".join(ch for ch in sequence.upper() if ch in _VALID_DNA)
    if len(cleaned) < 24:
        return []
    step = max(1, max_chunk_bp - overlap_bp)
    chunks: list[str] = []
    for start in range(0, len(cleaned), step):
        frag = cleaned[start : start + max_chunk_bp]
        if len(frag) < 24 and chunks:
            break
        block = f"[START_DNA]{frag}[END_DNA]"
        if metadata and start == 0:
            block = f"{metadata.strip()}\n{block}"
        chunks.append(block)
        if start + max_chunk_bp >= len(cleaned):
            break
    return chunks


def format_code(
    code: str,
    *,
    language: str | None = None,
    filename: str | None = None,
) -> str | None:
    """Format scientific code cleanly with optional language/filename metadata."""
    cleaned = _CONTROL_RE.sub("", code).replace("\r\n", "\n").replace("\r", "\n").strip("\n")
    header_parts: list[str] = []
    if language:
        header_parts.append(f"# language: {language.strip()}")
    if filename:
        header_parts.append(f"# file: {filename.strip()}")
    out = ("\n".join(header_parts) + "\n" + cleaned) if header_parts else cleaned
    return out if passes_quality_filter(out, domain="code") else None


def _parse_messages(raw: Any) -> list[dict[str, Any]] | None:
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str):
        s = raw.strip()
        if s.startswith("["):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return parsed
            except json.JSONDecodeError:
                return None
    return None


def format_agentic_trace(messages: list[dict[str, Any]]) -> str | None:
    """Serialize multi-turn conversations with <think>, <tool_call>, and <tool_response> tags."""
    if not messages:
        return None
    blocks: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or msg.get("from") or "user").strip().lower()
        if role == "human":
            role = "user"
        elif role in {"gpt", "model"}:
            role = "assistant"
        elif role in {"observation", "function"}:
            role = "tool"

        body_parts: list[str] = []
        thinking = msg.get("thinking") or msg.get("reasoning") or msg.get("thought")
        if thinking:
            body_parts.append(f"<|think|>{str(thinking).strip()}<|/think|>")

        tool_calls = msg.get("tool_calls")
        if isinstance(tool_calls, list):
            for tc in tool_calls:
                payload = json.dumps(tc, ensure_ascii=False, separators=(",", ":")) if isinstance(tc, dict) else str(tc)
                body_parts.append(f"<|tool_call|>{payload}<|/tool_call|>")

        code_exec = msg.get("code_exec")
        if code_exec:
            body_parts.append(f"<|code_exec|>{str(code_exec).strip()}<|/code_exec|>")

        content = msg.get("content") if msg.get("content") is not None else msg.get("value", "")
        content_str = str(content).strip()
        if content_str:
            if role == "tool" and "<|tool_response|>" not in content_str:
                body_parts.append(f"<|tool_response|>{content_str}<|/tool_response|>")
            else:
                body_parts.append(content_str)

        if body_parts:
            blocks.append(f"<|im_start|>{role}\n" + "\n".join(body_parts) + "<|im_end|>")

    out = _clean_text("\n".join(blocks))
    return out if passes_quality_filter(out, domain="agentic") else None


def format_record(record: dict[str, Any], domain: str) -> list[str]:
    """Dispatch a raw dataset dict to zero or more formatted training documents."""
    if domain == "papers":
        doc = format_paper(
            title=record.get("title"),
            abstract=record.get("abstract"),
            body=record.get("body"),
            text=record.get("text") or record.get("content"),
            references=record.get("references"),
        )
        return [doc] if doc else []

    if domain in {"stem_edu", "math"}:
        if "problem" in record and "solution" in record:
            text = f"Problem:\n{record['problem']}\n\nSolution:\n{record['solution']}"
        elif "question" in record and "answer" in record:
            text = f"Question:\n{record['question']}\n\nAnswer:\n{record['answer']}"
        else:
            text = str(record.get("text") or record.get("content") or "")
        out = _clean_text(text)
        return [out] if passes_quality_filter(out, domain=domain) else []

    if domain == "code":
        if isinstance(record.get("cells"), list) and isinstance(record.get("types"), list):
            parts = []
            for cell, ctype in zip(record["cells"], record["types"]):
                header = "# %% [markdown]" if str(ctype).lower() == "markdown" else "# %%"
                parts.append(f"{header}\n{str(cell).rstrip()}")
            raw = "\n\n".join(parts)
            lang = "jupyter-python"
        else:
            raw = record.get("content") or record.get("code") or record.get("text") or ""
            lang = record.get("language") or record.get("lang")
        doc = format_code(
            str(raw),
            language=lang,
            filename=record.get("max_stars_repo_path") or record.get("path"),
        )
        return [doc] if doc else []

    if domain == "chemistry":
        if any(k in record for k in ("smiles", "SMILES", "PUBCHEM_SMILES", "selfies", "SELFIES", "iupac")):
            props = record.get("properties") if isinstance(record.get("properties"), dict) else None
            if props is None and record.get("target") is not None:
                props = {"target": record["target"]}
            doc = format_chemistry(
                smiles=record.get("smiles") or record.get("SMILES") or record.get("PUBCHEM_SMILES"),
                selfies=record.get("selfies") or record.get("SELFIES"),
                iupac=record.get("iupac") or record.get("IUPAC"),
                properties=props,
                text=record.get("text") or record.get("description") or record.get("caption"),
            )
            return [doc] if doc else []
        if str(record.get("input") or "").strip() and str(record.get("output") or "").strip():
            doc = format_agentic_trace(
                [
                    {"role": "user", "content": str(record["input"])},
                    {"role": "assistant", "content": str(record["output"])},
                ]
            )
            return [doc] if doc else []
        msgs = _parse_messages(record.get("messages") or record.get("conversations"))
        if msgs is not None:
            doc = format_agentic_trace(msgs)
            return [doc] if doc else []
        text = str(record.get("text") or record.get("content") or "")
        if "[START_SMILES]" not in text:
            text = _INLINE_SMILES_RE.sub(r"\1[START_SMILES]\2[END_SMILES]", text)
        if "[START_SELFIES]" not in text:
            text = _INLINE_SELFIES_RE.sub(r"\1[START_SELFIES]\2[END_SELFIES]", text)
        out = _clean_text(text)
        return [out] if passes_quality_filter(out, domain="chemistry") else []

    if domain == "proteins":
        if str(record.get("split") or "").lower() in {"test", "eval", "validation"}:
            return []
        seq = record.get("sequence") or record.get("seq")
        if seq:
            go_terms = [
                x
                for key in ("go_mf", "go_bp", "go_cc")
                if (val := record.get(key))
                for x in (val if isinstance(val, list) else [val])
                if str(x).strip()
            ]
            domains = (
                record.get("domains")
                or record.get("pfam")
                or record.get("labels_str")
                or record.get("interpro_entries")
                or (go_terms or None)
            )
            func_str = _as_text(
                record.get("functional_annotation")
                or record.get("function")
                or record.get("description")
                or record.get("text")
            )
            cat_str = _as_text(record.get("catalytic_mechanism"))
            if cat_str and func_str:
                func_str = f"{func_str}\nCatalytic mechanism: {cat_str}"
            doc = format_protein(
                str(seq),
                name=record.get("rep_protein_name") or record.get("protein_name") or record.get("name") or record.get("uniprot_id") or record.get("id"),
                organism=record.get("rep_organism") or record.get("organism") or record.get("common_taxon"),
                function=func_str or cat_str,
                domains=domains,
            )
            return [doc] if doc else []
        text = str(record.get("text") or "")
        out = _clean_text(text)
        return [out] if passes_quality_filter(out, domain="proteins") else []

    if domain == "dna":
        seq = record.get("sequence") or record.get("seq") or record.get("text") or ""
        meta = record.get("description") or record.get("organism") or record.get("id")
        return format_dna_chunks(str(seq), metadata=str(meta) if meta else None)

    if domain == "agentic":
        msgs = _parse_messages(record.get("messages") or record.get("conversations"))
        if msgs is not None:
            doc = format_agentic_trace(msgs)
            return [doc] if doc else []
        if str(record.get("input") or "").strip() and str(record.get("output") or "").strip():
            doc = format_agentic_trace(
                [
                    {"role": "user", "content": str(record["input"])},
                    {"role": "assistant", "content": str(record["output"])},
                ]
            )
            return [doc] if doc else []
        if "question" in record or "problem" in record or "instruction" in record:
            prompt = record.get("question") or record.get("problem") or record.get("instruction")
            thought = record.get("reasoning") or record.get("thought") or record.get("cot")
            answer = record.get("answer") or record.get("solution") or record.get("response") or record.get("output") or ""
            subj = f"Subject: {record['subject']}\n" if record.get("subject") else ""
            synthetic_msgs = [
                {"role": "user", "content": f"{subj}{prompt}"},
                {"role": "assistant", "thinking": thought, "content": str(answer)},
            ]
            doc = format_agentic_trace(synthetic_msgs)
            return [doc] if doc else []
        text = str(record.get("text") or record.get("content") or "")
        out = _clean_text(text)
        return [out] if passes_quality_filter(out, domain="agentic") else []

    text = str(record.get("text") or record.get("content") or "")
    out = _clean_text(text)
    return [out] if passes_quality_filter(out, domain=domain) else []
