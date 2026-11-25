"""Load FemtoScience through transformers' remote-code path (no femtoscience install needed).

    pip install torch transformers safetensors tokenizers
    python examples/generate_hf.py --model <hf-repo-id-or-local-dir> [--revision stage1-185B]

The remote code implements forward() with a tuple KV cache; it does not wire up
``GenerationMixin``, so this example runs its own KV-cached greedy/top-p loop.
"""

from __future__ import annotations

import argparse

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@torch.no_grad()
def generate(model, input_ids: torch.Tensor, max_new_tokens: int, eos_id: int, temperature: float, top_p: float):
    out = model(input_ids, use_cache=True)
    past, logits = out.past_key_values, out.logits[:, -1, :]
    generated: list[int] = []
    for _ in range(max_new_tokens):
        if temperature <= 0:
            nxt = int(logits.argmax(-1))
        else:
            probs = torch.softmax(logits.float() / temperature, dim=-1)
            sp, si = probs.sort(descending=True)
            keep = sp.cumsum(-1) - sp < top_p
            sp = sp * keep
            nxt = int(si[0, torch.multinomial(sp[0] / sp[0].sum(), 1)])
        generated.append(nxt)
        if nxt == eos_id:
            break
        out = model(torch.tensor([[nxt]], device=input_ids.device), past_key_values=past, use_cache=True)
        past, logits = out.past_key_values, out.logits[:, -1, :]
    return generated


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--prompt", default="Aspirin, [START_SMILES]CC(=O)Oc1ccccc1C(=O)O[END_SMILES], is")
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.0)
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
    new = generate(model, ids, args.max_new_tokens, tok.eos_token_id, args.temperature, args.top_p)
    print(args.prompt + tok.decode(new))


if __name__ == "__main__":
    main()
