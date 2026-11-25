"""Load FemtoScience through transformers' remote-code path (no femtoscience install needed).

    pip install torch transformers safetensors tokenizers
    python examples/generate_hf.py --model <hf-repo-id-or-local-dir> [--revision stage1-185B]

The remote code uses transformers' standard KV cache (``DynamicCache``) and ``GenerationMixin``, so
``model.generate()`` works as for any causal LM (greedy, sampling, batched with left padding).
"""

from __future__ import annotations

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--prompt", default="Aspirin, [START_SMILES]CC(=O)Oc1ccccc1C(=O)O[END_SMILES], is")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision, trust_remote_code=True)
    dtype = torch.bfloat16 if args.device.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, trust_remote_code=True, dtype=dtype
    ).to(args.device)
    model.eval()

    ids = torch.tensor([tok.encode(args.prompt)], device=args.device)  # no BOS, as in pretraining
    sampling = {"do_sample": True, "temperature": args.temperature, "top_p": args.top_p} if args.temperature > 0 else {"do_sample": False}
    with torch.no_grad():
        out = model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=args.max_new_tokens,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
            **sampling,
        )
    print(args.prompt + tok.decode(out[0, ids.shape[1]:].tolist()))


if __name__ == "__main__":
    main()
