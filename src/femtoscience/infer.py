"""Fast KV-cached generation and lossless MTP-1 speculative decoding for FemtoScienceMoE."""

from __future__ import annotations

import contextlib
import time
from collections.abc import Iterable

import torch
import torch.nn.functional as F

from femtoscience.data.loader import compute_position_ids
from femtoscience.model import FemtoScienceMoE, StaticKVCache


def _sample_from_logits(
    logits: torch.Tensor, temperature: float, top_p: float
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Sample next token ids from (B, V) logits; return (ids, probs_or_none)."""
    if temperature <= 0.0:
        return torch.argmax(logits, dim=-1), None

    probs = F.softmax(logits.float() / temperature, dim=-1)
    if 0.0 < top_p < 1.0:
        top_k = min(256, probs.shape[-1])
        tk_probs, tk_idx = torch.topk(probs, top_k, dim=-1)
        if bool((tk_probs.sum(dim=-1) >= top_p).all().item()):
            cum = torch.cumsum(tk_probs, dim=-1)
            drop = (cum - tk_probs) > top_p
            drop[..., 0] = False
            tk_probs = torch.where(drop, 0.0, tk_probs)
            tk_probs = tk_probs / tk_probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            sel = torch.multinomial(tk_probs, num_samples=1)
            return tk_idx.gather(-1, sel).squeeze(-1), probs
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        cum = torch.cumsum(sorted_probs, dim=-1)
        drop = (cum - sorted_probs) > top_p
        drop[..., 0] = False
        sorted_probs = torch.where(drop, 0.0, sorted_probs)
        probs = torch.zeros_like(probs).scatter_(-1, sorted_idx, sorted_probs)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    tok = torch.multinomial(probs, num_samples=1).squeeze(-1)
    return tok, probs


def _decode_trunk_step(
    model: FemtoScienceMoE,
    kv_cache: StaticKVCache,
    tok_in: torch.Tensor,
    pos_in: torch.Tensor,
    slot_in: torch.Tensor,
    mask_in: torch.Tensor,
    kv_len: int | None,
) -> torch.Tensor:
    _, logits = model.forward_trunk(
        tok_in,
        position_ids=pos_in,
        kv_cache=kv_cache,
        cache_pos=slot_in,
        kv_len=kv_len,
        attn_mask=mask_in,
        last_only=True,
    )
    return logits[:, 0, :]


def _get_decode_step_fn(model: FemtoScienceMoE, *, compile_decode: bool, device: torch.device):
    if not (compile_decode and device.type == "cuda"):
        return _decode_trunk_step
    compiled = getattr(model, "_compiled_decode_step_fn", None)
    if compiled is None:
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)
        compiled = torch.compile(_decode_trunk_step, mode="default")
        model._compiled_decode_step_fn = compiled  # type: ignore[attr-defined]
    return compiled


def _resolve_stop_set(stop_token_ids: Iterable[int] | None, eos_id: int | None) -> set[int]:
    if stop_token_ids is not None:
        return {int(x) for x in stop_token_ids}
    return {int(eos_id)} if eos_id is not None else set()


@torch.no_grad()
def generate_cached(
    model: FemtoScienceMoE,
    prompts: list[list[int]],
    *,
    max_new_tokens: int = 128,
    per_prompt_max_new: list[int] | None = None,
    temperature: float = 0.0,
    top_p: float = 1.0,
    stop_token_ids: Iterable[int] | None = None,
    pad_token_id: int | None = None,
    eos_id: int | None = None,
    return_full: bool = False,
    device: str | torch.device | None = None,
    compile_decode: bool = False,
    stop_check_interval: int | None = None,
) -> list[list[int]]:
    """Batched left-padded KV-cached decoding for variable-length token prompts."""
    if not prompts:
        return []
    if any(len(p) == 0 for p in prompts):
        raise ValueError("All prompts must contain at least 1 token")
    bsz = len(prompts)
    if per_prompt_max_new is not None:
        if len(per_prompt_max_new) != bsz:
            raise ValueError("per_prompt_max_new must match len(prompts)")
        budgets = [min(max_new_tokens, max(0, int(m))) for m in per_prompt_max_new]
    else:
        budgets = [max(0, int(max_new_tokens))] * bsz
    max_steps = max(budgets, default=0)
    if max_steps <= 0:
        return [list(p) if return_full else [] for p in prompts]

    dev = torch.device(device) if device is not None else next(model.parameters()).device
    model.eval()
    stop_set = _resolve_stop_set(stop_token_ids, eos_id)
    pad_id = 0 if pad_token_id is None else int(pad_token_id)

    max_prompt = max(len(p) for p in prompts)
    raw_total = max_prompt + max_steps
    use_static_kv = compile_decode and dev.type == "cuda"
    max_total = ((raw_total + 255) // 256) * 256 if use_static_kv else raw_total
    model._ensure_rope(max(model.cfg.seq_len, max_total), dev)

    x_cpu = torch.full((bsz, max_prompt), pad_id, dtype=torch.long)
    pos_cpu = torch.zeros((bsz, max_prompt), dtype=torch.long)
    valid_cpu = torch.zeros((bsz, max_total), dtype=torch.bool)
    next_pos_cpu = torch.zeros(bsz, dtype=torch.long)

    for b, p in enumerate(prompts):
        pad_len = max_prompt - len(p)
        p_t = torch.tensor(p, dtype=torch.long)
        x_cpu[b, pad_len:] = p_t
        valid_cpu[b, pad_len:max_prompt] = True
        if eos_id is not None:
            pos_b = compute_position_ids(p_t.unsqueeze(0), int(eos_id))[0]
        else:
            pos_b = torch.arange(len(p), dtype=torch.long)
        pos_cpu[b, pad_len:] = pos_b
        last_pos = int(pos_b[-1].item())
        next_pos_cpu[b] = 0 if (eos_id is not None and p[-1] == eos_id) else last_pos + 1

    non_blk = dev.type == "cuda"
    input_ids = x_cpu.to(dev, non_blocking=non_blk)
    prompt_pos = pos_cpu.to(dev, non_blocking=non_blk)
    key_valid = valid_cpu.to(dev, non_blocking=non_blk)
    next_pos = next_pos_cpu.to(dev, non_blocking=non_blk)

    q_idx = torch.arange(max_prompt, device=dev)[:, None]
    k_idx = torch.arange(max_prompt, device=dev)[None, :]
    causal = q_idx >= k_idx
    p_valid = key_valid[:, :max_prompt]
    # Let left-pad query positions attend to themselves to avoid all-False softmax NaNs.
    self_diag = (q_idx == k_idx).unsqueeze(0) & (~p_valid[:, :, None])
    prefill_mask = ((causal.unsqueeze(0) & p_valid[:, None, :]) | self_diag).unsqueeze(1)

    kv_dtype = torch.bfloat16 if dev.type == "cuda" else next(model.parameters()).dtype
    kv_cache = StaticKVCache.allocate(
        model.cfg, batch_size=bsz, max_seq_len=max_total, device=dev, dtype=kv_dtype
    )
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if dev.type == "cuda"
        else contextlib.nullcontext()
    )

    gen_buf = torch.full((bsz, max_steps), pad_id, dtype=torch.long, device=dev)
    finished = torch.zeros(bsz, dtype=torch.bool, device=dev)
    budget_t = torch.tensor(budgets, dtype=torch.long, device=dev)
    stop_t = torch.tensor(sorted(stop_set), dtype=torch.long, device=dev) if stop_set else None
    check_every = (
        stop_check_interval
        if stop_check_interval is not None
        else (16 if dev.type == "cuda" else 1)
    )
    step_fn = _get_decode_step_fn(model, compile_decode=compile_decode, device=dev)
    cache_slot = torch.tensor([max_prompt], dtype=torch.long, device=dev)

    with amp_ctx:
        _, logits = model.forward_trunk(
            input_ids,
            position_ids=prompt_pos,
            kv_cache=kv_cache,
            cache_pos=torch.arange(max_prompt, device=dev, dtype=torch.long),
            kv_len=max_prompt,
            attn_mask=prefill_mask,
            last_only=True,
        )
        next_tok, _ = _sample_from_logits(logits[:, 0, :], temperature, top_p)
        gen_buf[:, 0] = next_tok
        if stop_t is not None:
            finished |= (next_tok.unsqueeze(1) == stop_t).any(dim=1)
        finished |= budget_t <= 1

        for step in range(1, max_steps):
            if step % check_every == 0 and bool(finished.all().item()):
                break
            cur_len = max_prompt + step - 1
            key_valid[:, cur_len] = True
            step_pos = next_pos.unsqueeze(1)
            if eos_id is not None:
                is_eos = next_tok == int(eos_id)
                next_pos = torch.where(is_eos, torch.zeros_like(next_pos), next_pos + 1)
            else:
                next_pos = next_pos + 1

            dec_mask = (
                key_valid[:, None, None, :]
                if use_static_kv
                else key_valid[:, None, None, : cur_len + 1]
            )
            step_logits = step_fn(
                model,
                kv_cache,
                next_tok.unsqueeze(1),
                step_pos,
                cache_slot,
                dec_mask,
                None if use_static_kv else cur_len + 1,
            )
            cache_slot.add_(1)
            next_tok, _ = _sample_from_logits(step_logits, temperature, top_p)
            gen_buf[:, step] = next_tok
            if stop_t is not None:
                finished |= (next_tok.unsqueeze(1) == stop_t).any(dim=1)
            finished |= (step + 1) >= budget_t

    raw_rows = gen_buf.tolist()
    generated: list[list[int]] = []
    for b, max_b in enumerate(budgets):
        seq = raw_rows[b][:max_b]
        if stop_set:
            trimmed: list[int] = []
            for tid in seq:
                trimmed.append(tid)
                if tid in stop_set:
                    break
            generated.append(trimmed)
        else:
            generated.append(seq)

    if return_full:
        return [list(p) + g for p, g in zip(prompts, generated)]
    return generated


@torch.no_grad()
def generate_mtp_speculative(
    model: FemtoScienceMoE,
    prompt_ids: list[int],
    *,
    max_new_tokens: int = 128,
    temperature: float = 0.0,
    top_p: float = 1.0,
    stop_token_ids: Iterable[int] | None = None,
    eos_id: int | None = None,
    device: str | torch.device | None = None,
) -> tuple[list[int], dict[str, float]]:
    """Lossless Leviathan speculative decoding backed by trained Depth-1 MTPHead."""
    if not prompt_ids:
        raise ValueError("Prompt must contain at least 1 token")
    t0 = time.perf_counter()

    if model.mtp is None or max_new_tokens <= 1:
        out = generate_cached(
            model,
            [prompt_ids],
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            stop_token_ids=stop_token_ids,
            eos_id=eos_id,
            device=device,
        )[0]
        dt = max(1e-6, time.perf_counter() - t0)
        return out, {
            "tokens_generated": float(len(out)),
            "drafts_proposed": 0.0,
            "drafts_accepted": 0.0,
            "acceptance_rate": 0.0,
            "tok_per_sec": len(out) / dt,
        }

    dev = torch.device(device) if device is not None else next(model.parameters()).device
    model.eval()
    stop_set = _resolve_stop_set(stop_token_ids, eos_id)

    prompt_len = len(prompt_ids)
    max_total = prompt_len + max_new_tokens + 2
    model._ensure_rope(max(model.cfg.seq_len, max_total), dev)

    kv_dtype = torch.bfloat16 if dev.type == "cuda" else next(model.parameters()).dtype
    kv_cache = StaticKVCache.allocate(
        model.cfg, batch_size=1, max_seq_len=max_total, device=dev, dtype=kv_dtype
    )
    amp_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if dev.type == "cuda"
        else contextlib.nullcontext()
    )

    prompt_t = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
    if eos_id is not None:
        prompt_pos = compute_position_ids(prompt_t, int(eos_id))
    else:
        prompt_pos = torch.arange(prompt_len, dtype=torch.long, device=dev).unsqueeze(0)

    def _adv_pos(prev_pos: int, tok_id: int) -> int:
        return 0 if (eos_id is not None and tok_id == int(eos_id)) else prev_pos + 1

    generated: list[int] = []
    drafts_proposed = 0
    drafts_accepted = 0

    with amp_ctx:
        h_prompt, logits = model.forward_trunk(
            prompt_t,
            position_ids=prompt_pos,
            kv_cache=kv_cache,
            cache_pos=torch.arange(prompt_len, dtype=torch.long, device=dev),
            kv_len=prompt_len,
            last_only=True,
        )
        tok0_t, _ = _sample_from_logits(logits[:, 0, :], temperature, top_p)
        cur_tok = int(tok0_t[0].item())
        generated.append(cur_tok)
        if cur_tok in stop_set or len(generated) >= max_new_tokens:
            dt = max(1e-6, time.perf_counter() - t0)
            return generated, {
                "tokens_generated": float(len(generated)),
                "drafts_proposed": 0.0,
                "drafts_accepted": 0.0,
                "acceptance_rate": 0.0,
                "tok_per_sec": len(generated) / dt,
            }

        cur_pos = _adv_pos(int(prompt_pos[0, -1].item()), prompt_ids[-1])
        trunk_len = prompt_len
        mtp_len = prompt_len - 1

        # Prefill MTP KV slots 0..L-2 aligned with input_ids[1:] and position_ids[1:]
        if prompt_len > 1:
            cos, sin = model._ensure_rope(max_total, dev)
            model.mtp.forward_hidden(
                h_prompt[:, :-1, :],
                model.tok_emb(prompt_t[:, 1:]),
                cos,
                sin,
                prompt_pos[:, 1:],
                kv_cache=kv_cache.mtp,
                cache_pos=torch.arange(prompt_len - 1, dtype=torch.long, device=dev),
                kv_len=mtp_len,
            )

        # Initial draft predicting token after cur_tok
        cos, sin = model._ensure_rope(max_total, dev)
        h_cur = h_prompt[:, -1:, :]
        cur_tok_t = torch.tensor([[cur_tok]], dtype=torch.long, device=dev)
        cur_pos_t = torch.tensor([[cur_pos]], dtype=torch.long, device=dev)
        mtp_h = model.mtp.forward_hidden(
            h_cur,
            model.tok_emb(cur_tok_t),
            cos,
            sin,
            cur_pos_t,
            kv_cache=kv_cache.mtp,
            cache_pos=torch.tensor([mtp_len], dtype=torch.long, device=dev),
            kv_len=mtp_len + 1,
        )
        mtp_len += 1
        draft_t, draft_probs = _sample_from_logits(model.lm_head(mtp_h)[:, 0, :], temperature, top_p)
        draft = int(draft_t[0].item())

        while len(generated) < max_new_tokens:
            draft_pos = _adv_pos(cur_pos, cur_tok)
            pair_ids = torch.tensor([[cur_tok, draft]], dtype=torch.long, device=dev)
            pair_pos = torch.tensor([[cur_pos, draft_pos]], dtype=torch.long, device=dev)
            pair_slots = torch.tensor([trunk_len, trunk_len + 1], dtype=torch.long, device=dev)
            h_two, logits_two = model.forward_trunk(
                pair_ids,
                position_ids=pair_pos,
                kv_cache=kv_cache,
                cache_pos=pair_slots,
                kv_len=trunk_len + 2,
                last_only=False,
            )
            drafts_proposed += 1

            if temperature <= 0.0:
                target_tok = int(torch.argmax(logits_two[0, 0]).item())
                accepted = target_tok == draft
            else:
                _, p1_probs = _sample_from_logits(logits_two[:, 0, :], temperature, top_p)
                assert p1_probs is not None and draft_probs is not None
                p_d = float(p1_probs[0, draft].item())
                q_d = max(1e-12, float(draft_probs[0, draft].item()))
                u = float(torch.rand((), device=dev).item())
                if u < min(1.0, p_d / q_d):
                    accepted = True
                    target_tok = draft
                else:
                    accepted = False
                    residual = (p1_probs - draft_probs).clamp_min(0.0)
                    res_sum = residual.sum()
                    if float(res_sum.item()) > 0.0:
                        target_tok = int(torch.multinomial(residual / res_sum, num_samples=1)[0].item())
                    else:
                        target_tok = int(torch.multinomial(p1_probs, num_samples=1)[0].item())

            if accepted:
                drafts_accepted += 1
                generated.append(draft)
                if draft in stop_set or len(generated) >= max_new_tokens:
                    break

                bonus_t, _ = _sample_from_logits(logits_two[:, 1, :], temperature, top_p)
                bonus_tok = int(bonus_t[0].item())
                generated.append(bonus_tok)
                if bonus_tok in stop_set or len(generated) >= max_new_tokens:
                    break

                trunk_len += 2
                bonus_pos = _adv_pos(draft_pos, draft)
                next_ids = torch.tensor([[draft, bonus_tok]], dtype=torch.long, device=dev)
                next_pos = torch.tensor([[draft_pos, bonus_pos]], dtype=torch.long, device=dev)
                mtp_slots = torch.tensor([mtp_len, mtp_len + 1], dtype=torch.long, device=dev)
                mtp_h = model.mtp.forward_hidden(
                    h_two,
                    model.tok_emb(next_ids),
                    cos,
                    sin,
                    next_pos,
                    kv_cache=kv_cache.mtp,
                    cache_pos=mtp_slots,
                    kv_len=mtp_len + 2,
                )
                mtp_len += 2
                draft_t, draft_probs = _sample_from_logits(
                    model.lm_head(mtp_h[:, 1:2, :])[:, 0, :], temperature, top_p
                )
                draft = int(draft_t[0].item())
                cur_tok = bonus_tok
                cur_pos = bonus_pos
            else:
                generated.append(target_tok)
                if target_tok in stop_set or len(generated) >= max_new_tokens:
                    break

                # Slot trunk_len holds cur_tok; overwrite discarded draft slot trunk_len + 1 next step.
                trunk_len += 1
                next_pos_val = _adv_pos(cur_pos, cur_tok)
                next_id_t = torch.tensor([[target_tok]], dtype=torch.long, device=dev)
                next_pos_t = torch.tensor([[next_pos_val]], dtype=torch.long, device=dev)
                mtp_slot = torch.tensor([mtp_len], dtype=torch.long, device=dev)
                mtp_h = model.mtp.forward_hidden(
                    h_two[:, 0:1, :],
                    model.tok_emb(next_id_t),
                    cos,
                    sin,
                    next_pos_t,
                    kv_cache=kv_cache.mtp,
                    cache_pos=mtp_slot,
                    kv_len=mtp_len + 1,
                )
                mtp_len += 1
                draft_t, draft_probs = _sample_from_logits(
                    model.lm_head(mtp_h)[:, 0, :], temperature, top_p
                )
                draft = int(draft_t[0].item())
                cur_tok = target_tok
                cur_pos = next_pos_val

    dt = max(1e-6, time.perf_counter() - t0)
    return generated, {
        "tokens_generated": float(len(generated)),
        "drafts_proposed": float(drafts_proposed),
        "drafts_accepted": float(drafts_accepted),
        "acceptance_rate": (drafts_accepted / drafts_proposed) if drafts_proposed > 0 else 0.0,
        "tok_per_sec": len(generated) / dt,
    }
