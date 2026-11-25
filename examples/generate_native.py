"""Generate with a FemtoScience release directory (or a native .pt checkpoint) using this repo.

    python examples/generate_native.py --model path/to/stage3            # local release dir
    python examples/generate_native.py --model <hf-repo-id> [--revision stage1-185B]

The base model is a pretrained (not instruction-tuned) LM: prompt it with the kind of text it
saw in pretraining, e.g. the start of a paper, a protein record, or a SMILES string.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from femtoscience.hub import cast_for_inference, load_pretrained
from femtoscience.infer import generate_cached, generate_mtp_speculative
from femtoscience.tokenizer import FemtoScienceTokenizer

DEFAULT_PROMPTS = [
    "The Schrödinger equation for a particle in a one-dimensional box",
    "Aspirin, [START_SMILES]CC(=O)Oc1ccccc1C(=O)O[END_SMILES], is",
    "Organism: Escherichia coli\n[START_AMINO]MKTVRQERLKSIV",
    "def reverse_complement(seq: str) -> str:\n",
]


def resolve(model: str, revision: str | None) -> Path:
    p = Path(model)
    if p.exists():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model, revision=revision))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="release dir, .pt checkpoint, or HF repo id")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--tokenizer", default=None, help="tokenizer dir (defaults to the release dir)")
    ap.add_argument("--prompt", action="append", default=None)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--speculative", action="store_true", help="lossless MTP-1 speculative decoding (batch 1)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    path = resolve(args.model, args.revision)
    model, _ = load_pretrained(path, args.device)
    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    model = cast_for_inference(model, dtype).eval()
    tok = FemtoScienceTokenizer.load(args.tokenizer or (path if path.is_dir() else path.parent))

    for prompt in args.prompt or DEFAULT_PROMPTS:
        # Pretraining packed documents as `doc <eos> doc <eos> ...` with no BOS token.
        ids = tok.encode(prompt, add_bos=False)
        # A prompt ending inside an open modality span must keep atomic residue/base tokens.
        for start, end in (("[START_AMINO]", "[END_AMINO]"), ("[START_DNA]", "[END_DNA]")):
            if prompt.rfind(start) > prompt.rfind(end):
                ids = tok.encode_open_span(prompt, end)
        with torch.no_grad():
            if args.speculative and model.mtp is not None:
                new_ids, stats = generate_mtp_speculative(
                    model, ids, max_new_tokens=args.max_new_tokens, eos_id=tok.eos_id, device=args.device
                )
                print(f"[speculative] {stats}")
            else:
                new_ids = generate_cached(
                    model,
                    [ids],
                    max_new_tokens=args.max_new_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    eos_id=tok.eos_id,
                    device=args.device,
                )[0]
        print("=" * 80)
        print(prompt + tok.decode(list(new_ids)))


if __name__ == "__main__":
    main()
