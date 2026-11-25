"""Deterministic multi-domain memory-mapped shard loader with EOS position resets."""

from __future__ import annotations

import bisect
import json
import queue
import threading
from pathlib import Path
from typing import Self

import numpy as np
import torch


def _ensure_nofile_limit(min_fd: int = 16384) -> None:
    """Raise soft RLIMIT_NOFILE so multi-thousand shard memmaps never hit EMFILE."""
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = hard if hard != resource.RLIM_INFINITY and hard < min_fd else min_fd
        if soft < target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except (ImportError, OSError, ValueError):
        pass


def compute_position_and_doc_ids(input_ids: torch.Tensor, eos_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute RoPE position_ids resetting after eos_id and monotonic per-token doc_ids."""
    _, seq_len = input_ids.shape
    seq_idx = torch.arange(seq_len, device=input_ids.device, dtype=torch.long).unsqueeze(0)
    reset = torch.zeros_like(input_ids, dtype=torch.bool)
    reset[:, 1:] = input_ids[:, :-1] == eos_id
    start_pos = torch.where(reset, seq_idx, 0)
    doc_start, _ = torch.cummax(start_pos, dim=1)
    doc_ids = torch.cumsum(reset.to(torch.int32), dim=1)
    return seq_idx - doc_start, doc_ids


def compute_position_ids(input_ids: torch.Tensor, eos_id: int) -> torch.Tensor:
    """Compute RoPE position_ids resetting to 0 immediately after each eos_id token."""
    return compute_position_and_doc_ids(input_ids, eos_id)[0]


class DomainShardSplit:
    """Memory-mapped view over one or more uint16 .bin shards for a single domain."""

    def __init__(self, domain_dir: Path, split: str = "train") -> None:
        self.domain_dir = Path(domain_dir)
        manifest = json.loads((self.domain_dir / "manifest.json").read_text())
        self.domain: str = manifest["domain"]
        self.eos_id: int = int(manifest["eos_id"])
        self.tokenizer_hash: str = manifest.get("tokenizer_hash", "")

        if split == "train":
            entries = manifest["train_shards"]
        elif split == "val":
            entries = [manifest["val_shard"]] if manifest["val_shard"]["tokens"] > 0 else []
        else:
            raise ValueError(f"Unknown split: {split}")

        self._mmaps: list[np.memmap] = []
        self._cum_ends: list[int] = []
        total = 0
        for entry in entries:
            fp = self.domain_dir / entry["file"]
            mm = np.memmap(fp, dtype=np.uint16, mode="r")
            if len(mm) == 0:
                continue
            self._mmaps.append(mm)
            total += len(mm)
            self._cum_ends.append(total)
        self.total_tokens = total

    def read_window(self, start: int, length: int) -> np.ndarray:
        """Read a contiguous window of `length` tokens, wrapping cleanly if shard < length."""
        if self.total_tokens == 0:
            raise RuntimeError(f"Empty {self.domain} shard split in {self.domain_dir}")
        if self.total_tokens < length:
            chunks = []
            pos = start % self.total_tokens
            rem = length
            while rem > 0:
                take = min(rem, self.total_tokens - pos)
                chunks.append(self._read_contiguous(pos, take))
                rem -= take
                pos = 0
            return np.concatenate(chunks)
        return self._read_contiguous(start % (self.total_tokens - length + 1), length)

    def _read_contiguous(self, start: int, length: int) -> np.ndarray:
        out = np.empty(length, dtype=np.uint16)
        copied = 0
        cur = start
        while copied < length:
            s_idx = bisect.bisect_right(self._cum_ends, cur)
            s_start = 0 if s_idx == 0 else self._cum_ends[s_idx - 1]
            local_off = cur - s_start
            mm = self._mmaps[s_idx]
            take = min(length - copied, len(mm) - local_off)
            out[copied : copied + take] = mm[local_off : local_off + take]
            copied += take
            cur += take
        return out


class MultiDomainDataLoader:
    """Stateless step-seeded multi-domain memmap loader for deterministic DDP resume."""

    def __init__(
        self,
        data_root: Path,
        weights: dict[str, float],
        *,
        batch_size: int,
        seq_len: int,
        seed: int = 42,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        _ensure_nofile_limit()
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.seed = seed
        self.rank = rank
        self.world_size = world_size

        self.domains: list[str] = []
        self.splits: list[DomainShardSplit] = []
        raw_weights: list[float] = []
        eos_ids: set[int] = set()

        for dom, w in weights.items():
            dom_dir = Path(data_root) / dom
            if not (dom_dir / "manifest.json").exists() or w <= 0:
                continue
            sp = DomainShardSplit(dom_dir, split="train")
            if sp.total_tokens == 0:
                continue
            self.domains.append(dom)
            self.splits.append(sp)
            raw_weights.append(float(w))
            eos_ids.add(sp.eos_id)

        if not self.splits:
            raise RuntimeError(f"No valid training shards found under {data_root}")
        if len(eos_ids) != 1:
            raise ValueError(f"Inconsistent eos_id across domains: {eos_ids}")
        self.eos_id = next(iter(eos_ids))

        w_arr = np.asarray(raw_weights, dtype=np.float64)
        self.probs = w_arr / w_arr.sum()

    def get_batch_cpu(self, step: int, micro_step: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        rng = np.random.default_rng((self.seed, step, micro_step, self.rank))
        dom_indices = rng.choice(len(self.splits), size=self.batch_size, p=self.probs)

        x_np = np.empty((self.batch_size, self.seq_len), dtype=np.int64)
        y_np = np.empty((self.batch_size, self.seq_len), dtype=np.int64)

        win = self.seq_len + 1
        for b, d_idx in enumerate(dom_indices):
            sp = self.splits[int(d_idx)]
            max_start = max(1, sp.total_tokens - win)
            offset = int(rng.integers(0, max_start))
            tokens = sp.read_window(offset, win).astype(np.int64)
            x_np[b] = tokens[:-1]
            y_np[b] = tokens[1:]

        return torch.from_numpy(x_np), torch.from_numpy(y_np)

    def get_batch(
        self, step: int, micro_step: int = 0, device: str | torch.device = "cpu"
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x_cpu, y_cpu = self.get_batch_cpu(step, micro_step)
        non_blocking = str(device).startswith("cuda")
        x = x_cpu.to(device, non_blocking=non_blocking)
        y = y_cpu.to(device, non_blocking=non_blocking)
        pos_ids = compute_position_ids(x, self.eos_id)
        return x, y, pos_ids


class PrefetchingMultiDomainLoader:
    """Single-worker thread prefetcher overlapping CPU memmap reads and pinning with GPU compute."""

    def __init__(
        self,
        loader: MultiDomainDataLoader,
        *,
        start_step: int,
        max_steps: int,
        grad_accum: int,
        max_prefetch: int = 4,
        pin_memory: bool = False,
    ) -> None:
        self.loader = loader
        self.start_step = start_step
        self.max_steps = max_steps
        self.grad_accum = grad_accum
        self.pin_memory = pin_memory
        self._q: queue.Queue[tuple[int, int, torch.Tensor, torch.Tensor] | None] = queue.Queue(
            maxsize=max(1, max_prefetch)
        )
        self._stop = threading.Event()
        self._exc: BaseException | None = None
        self._thread = threading.Thread(target=self._worker, name="femtoscience-prefetch", daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        try:
            for step in range(self.start_step, self.max_steps):
                for micro in range(self.grad_accum):
                    if self._stop.is_set():
                        return
                    x_cpu, y_cpu = self.loader.get_batch_cpu(step, micro_step=micro)
                    if self.pin_memory:
                        x_cpu = x_cpu.pin_memory()
                        y_cpu = y_cpu.pin_memory()
                    while not self._stop.is_set():
                        try:
                            self._q.put((step, micro, x_cpu, y_cpu), timeout=0.1)
                            break
                        except queue.Full:
                            continue
        except Exception as exc:  # noqa: BLE001
            self._exc = exc
        finally:
            while not self._stop.is_set():
                try:
                    self._q.put(None, timeout=0.1)
                    break
                except queue.Full:
                    continue

    def next_batch(
        self,
        step: int,
        micro_step: int = 0,
        device: str | torch.device = "cpu",
        *,
        return_doc_ids: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        while True:
            if self._exc is not None:
                raise RuntimeError("Prefetch worker failed") from self._exc
            try:
                item = self._q.get(timeout=0.5)
                break
            except queue.Empty:
                if not self._thread.is_alive() and self._exc is not None:
                    raise RuntimeError("Prefetch worker failed") from self._exc
                if self._stop.is_set():
                    raise RuntimeError("Prefetcher stopped")
        if item is None:
            if self._exc is not None:
                raise RuntimeError("Prefetch worker failed") from self._exc
            raise RuntimeError(f"Prefetch queue exhausted at step={step}, micro_step={micro_step}")
        s, m, x_cpu, y_cpu = item
        if (s, m) != (step, micro_step):
            raise RuntimeError(f"Prefetch mismatch: got {(s, m)}, expected {(step, micro_step)}")
        non_blocking = self.pin_memory and str(device).startswith("cuda")
        x = x_cpu.to(device, non_blocking=non_blocking)
        y = y_cpu.to(device, non_blocking=non_blocking)
        pos_ids, doc_ids = compute_position_and_doc_ids(x, self.loader.eos_id)
        if return_doc_ids:
            return x, y, pos_ids, doc_ids
        return x, y, pos_ids

    def close(self) -> None:
        self._stop.set()
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def iter_val_batches(
    split: DomainShardSplit,
    *,
    batch_size: int,
    seq_len: int,
    max_batches: int = 32,
    device: str | torch.device = "cpu",
    return_doc_ids: bool = False,
) -> list[tuple[torch.Tensor, ...]]:
    """Return deterministic sequential validation batches for a single domain."""
    win = seq_len + 1
    stride = seq_len
    n_avail = max(1, (split.total_tokens - 1) // stride) if split.total_tokens > 1 else 0
    if split.total_tokens <= win:
        n_windows = 1
    else:
        n_windows = min(n_avail, max_batches * batch_size)

    batches: list[tuple[torch.Tensor, ...]] = []
    for start_w in range(0, n_windows, batch_size):
        cur_b = min(batch_size, n_windows - start_w)
        x_np = np.empty((cur_b, seq_len), dtype=np.int64)
        y_np = np.empty((cur_b, seq_len), dtype=np.int64)
        for i in range(cur_b):
            tokens = split.read_window((start_w + i) * stride, win).astype(np.int64)
            x_np[i] = tokens[:-1]
            y_np[i] = tokens[1:]
        x = torch.from_numpy(x_np).to(device)
        y = torch.from_numpy(y_np).to(device)
        if return_doc_ids:
            pos_ids, doc_ids = compute_position_and_doc_ids(x, split.eos_id)
            batches.append((x, y, pos_ids, doc_ids))
        else:
            batches.append((x, y, compute_position_ids(x, split.eos_id)))
    return batches
