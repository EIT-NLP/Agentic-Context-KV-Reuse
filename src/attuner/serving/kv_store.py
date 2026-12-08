"""Position-independent CPU/disk KV cache store for vLLM and SGLang injection.

Each artifact is hashed solely by its token sequence (plus model/namespace tag),
completely independent of its logical position in any downstream prompt.
KV tensors are stored in contiguous ``[num_layers, 2, seq_len, num_kv_heads, head_dim]``
bfloat16/float16 layout (optionally pinned in host RAM) for fast async H2D DMA
scatter into either vLLM GPU PagedAttention blocks or SGLang TokenToKVPool buffers.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import torch

if TYPE_CHECKING:
    from .triton_kv_kernels import SGLangScatterPlan, VLLMScatterPlan


def content_hash(token_ids: Sequence[int], namespace: str = "artifact_base") -> str:
    """Deterministic position-independent content hash for a token span."""
    h = hashlib.blake2b(digest_size=16)
    h.update(namespace.encode("utf-8"))
    h.update(b"\x00")
    arr = torch.as_tensor(token_ids, dtype=torch.int64).cpu().numpy().tobytes()
    h.update(arr)
    return h.hexdigest()


@dataclass(frozen=True)
class CachedSpan:
    """A contiguous token span ``[start, end)`` backed by a cached KV entry."""

    start: int
    end: int
    key: str
    namespace: str
    kind: str  # "preamble" | "artifact" | "gap"


@dataclass(frozen=True)
class PromptPICLayout:
    """Exact PIC assembly plan for a prompt's cached prefix ``[0, prefix_end)``."""

    prompt_hash: str
    prompt_len: int
    prefix_end: int  # Block-aligned number of tokens injected from KV store
    spans: tuple[CachedSpan, ...]


class ArtifactKVStore:
    """Thread-safe RAM + optional disk store for position-independent KV caches.

    Supports cross-process sharing via ``storage_dir``: an offline worker running
    the unmodified base model populates ``artifact_base`` entries, while an online
    vLLM worker running Merged Attuner (or single-engine PEFT LoRA) reads them
    directly into GPU PagedAttention blocks.
    """

    def __init__(
        self,
        storage_dir: str | Path | None = None,
        *,
        pin_memory: bool = False,
        pack_mode: str = "packed",
        max_memory_bytes: int | None = None,
    ) -> None:
        if pack_mode not in ("packed", "split", "both"):
            raise ValueError(f"Unsupported pack_mode={pack_mode!r}; expected 'packed', 'split', or 'both'")
        self.storage_dir = Path(storage_dir) if storage_dir else None
        if self.storage_dir is not None:
            self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.pin_memory = pin_memory and torch.cuda.is_available()
        self.pack_mode = pack_mode
        self.max_memory_bytes = max_memory_bytes
        self._lock = threading.RLock()
        self._entries: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._packed_entries: OrderedDict[str, torch.Tensor] = OrderedDict()  # [T, L, H_kv, 2*D] token-first pinned for zero-copy sliced DMA
        self._layouts: dict[str, PromptPICLayout] = {}
        self._total_bytes = 0

    def _entry_bytes(self, key: str) -> int:
        total = 0
        e = self._entries.get(key)
        if e is not None:
            total += e.numel() * e.element_size()
        p = self._packed_entries.get(key)
        if p is not None:
            total += p.numel() * p.element_size()
        return total

    def _evict_if_needed_locked(self, protect_key: str | None = None) -> None:
        if self.max_memory_bytes is None or self.max_memory_bytes <= 0:
            return
        primary = self._packed_entries if self.pack_mode == "packed" else self._entries
        while self._total_bytes > self.max_memory_bytes and len(primary) > 1:
            victim = next(iter(primary))
            if victim == protect_key:
                primary.move_to_end(victim)
                victim = next(iter(primary))
                if victim == protect_key:
                    break
            self._total_bytes -= self._entry_bytes(victim)
            self._entries.pop(victim, None)
            self._packed_entries.pop(victim, None)

    def _meta_path(self) -> Path | None:
        if self.storage_dir is None:
            return None
        return self.storage_dir / "store_meta.json"

    def validate_or_write_meta(
        self,
        *,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: str,
        tp_size: int = 1,
    ) -> dict[str, int | str]:
        """Validate KV store geometry against the live engine, writing ``store_meta.json`` if absent."""
        expected: dict[str, int | str] = {
            "num_layers": int(num_layers),
            "num_kv_heads": int(num_kv_heads),
            "head_dim": int(head_dim),
            "dtype": str(dtype),
            "tp_size": int(tp_size),
        }
        mpath = self._meta_path()
        if mpath is None:
            return expected
        with self._lock:
            if mpath.is_file():
                existing = json.loads(mpath.read_text())
                for k, v in expected.items():
                    if k in existing and existing[k] != v:
                        raise ValueError(
                            f"ArtifactKVStore metadata mismatch at {mpath}: "
                            f"{k} expected {v!r}, store has {existing[k]!r}"
                        )
                return existing
            tmp = mpath.with_suffix(f".{os.getpid()}.{threading.get_ident()}.json.tmp")
            tmp.write_text(json.dumps(expected, indent=2) + "\n")
            tmp.replace(mpath)
            return expected

    def _entry_path(self, key: str) -> Path | None:
        if self.storage_dir is None:
            return None
        return self.storage_dir / f"kv_{key}.pt"

    def _layout_path(self, prompt_hash: str) -> Path | None:
        if self.storage_dir is None:
            return None
        return self.storage_dir / f"layout_{prompt_hash}.json"

    def _can_cache_in_ram(self, entry_bytes: int) -> bool:
        if self.storage_dir is None:
            return True
        if self.max_memory_bytes is None or self.max_memory_bytes <= 0:
            return True
        return entry_bytes <= self.max_memory_bytes

    def has(self, key: str) -> bool:
        with self._lock:
            if key in self._entries or key in self._packed_entries:
                return True
        path = self._entry_path(key)
        return bool(path and path.is_file())

    def _pack_for_dma(self, cpu_kv: torch.Tensor) -> torch.Tensor:
        # Token-first [T, L, H_kv, 2*D]: any token slice [lo:hi] stays contiguous & pinned for true async DMA
        packed = torch.cat((cpu_kv[:, 0], cpu_kv[:, 1]), dim=-1).permute(1, 0, 2, 3).contiguous()
        if self.pin_memory:
            packed = packed.pin_memory()
        return packed

    def _prepare_entry(self, cpu_kv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        cpu_kv = cpu_kv.detach().to("cpu").contiguous()
        packed: torch.Tensor | None = None
        if self.pack_mode in ("packed", "both"):
            packed = self._pack_for_dma(cpu_kv)
        if self.pack_mode in ("split", "both") and self.pin_memory and not cpu_kv.is_pinned():
            cpu_kv = cpu_kv.pin_memory()
        return cpu_kv, packed

    def put(self, key: str, kv: torch.Tensor, *, persist: bool = True) -> None:
        """Store KV tensor of shape ``[num_layers, 2, seq_len, num_kv_heads, head_dim]``."""
        if kv.ndim != 5 or kv.shape[1] != 2:
            raise ValueError(f"Expected KV shape [L, 2, T, H_kv, D], got {tuple(kv.shape)}")
        raw_cpu = kv.detach().to("cpu").contiguous()
        if persist and self.storage_dir is not None:
            path = self._entry_path(key)
            assert path is not None
            tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.pt.tmp")
            torch.save(raw_cpu, tmp)
            tmp.replace(path)
        cpu_kv, packed = self._prepare_entry(raw_cpu)
        new_bytes = (
            (packed.numel() * packed.element_size() if (self.pack_mode == "packed" and packed is not None) else 0)
            + (cpu_kv.numel() * cpu_kv.element_size() if self.pack_mode != "packed" else 0)
            + (packed.numel() * packed.element_size() if (self.pack_mode == "both" and packed is not None) else 0)
        )
        with self._lock:
            self._total_bytes -= self._entry_bytes(key)
            self._entries.pop(key, None)
            self._packed_entries.pop(key, None)
            if self._can_cache_in_ram(new_bytes):
                if self.pack_mode == "packed" and packed is not None:
                    # Zero RAM duplication: drop raw split copy when only packed DMA layout is needed
                    self._packed_entries[key] = packed
                    self._packed_entries.move_to_end(key)
                else:
                    self._entries[key] = cpu_kv
                    self._entries.move_to_end(key)
                    if packed is not None:
                        self._packed_entries[key] = packed
                        self._packed_entries.move_to_end(key)
                self._total_bytes += self._entry_bytes(key)
                self._evict_if_needed_locked(protect_key=key)

    def get(self, key: str) -> torch.Tensor | None:
        with self._lock:
            tensor = self._entries.get(key)
            if tensor is not None:
                self._entries.move_to_end(key)
                if key in self._packed_entries:
                    self._packed_entries.move_to_end(key)
                return tensor
            packed = self._packed_entries.get(key)
            if packed is not None:
                # Unpack on the fly from RAM-resident token-first [T, L, H_kv, 2*D] without hitting disk
                self._packed_entries.move_to_end(key)
                head_dim = packed.shape[-1] // 2
                lt = packed.permute(1, 0, 2, 3)
                k, v = lt.split(head_dim, dim=-1)
                return torch.stack((k, v), dim=1).contiguous()
        path = self._entry_path(key)
        if path is not None and path.is_file():
            loaded = torch.load(path, map_location="cpu", weights_only=True).contiguous()
            cpu_kv, packed = self._prepare_entry(loaded)
            new_bytes = (
                (packed.numel() * packed.element_size() if (self.pack_mode == "packed" and packed is not None) else 0)
                + (cpu_kv.numel() * cpu_kv.element_size() if self.pack_mode != "packed" else 0)
                + (packed.numel() * packed.element_size() if (self.pack_mode == "both" and packed is not None) else 0)
            )
            if self._can_cache_in_ram(new_bytes):
                with self._lock:
                    self._total_bytes -= self._entry_bytes(key)
                    if self.pack_mode == "packed" and packed is not None:
                        self._packed_entries[key] = packed
                        self._packed_entries.move_to_end(key)
                    else:
                        self._entries[key] = cpu_kv
                        self._entries.move_to_end(key)
                        if packed is not None:
                            self._packed_entries[key] = packed
                            self._packed_entries.move_to_end(key)
                    self._total_bytes += self._entry_bytes(key)
                    self._evict_if_needed_locked(protect_key=key)
            return cpu_kv
        return None

    def get_packed(self, key: str) -> torch.Tensor | None:
        with self._lock:
            packed = self._packed_entries.get(key)
            if packed is not None:
                self._packed_entries.move_to_end(key)
                if key in self._entries:
                    self._entries.move_to_end(key)
                return packed
            raw = self._entries.get(key)
            if raw is not None:
                self._entries.move_to_end(key)
        if raw is not None:
            packed = self._pack_for_dma(raw)
            with self._lock:
                # Guard against concurrent put() replacing raw while we packed outside the lock
                if self._entries.get(key) is raw:
                    packed_bytes = packed.numel() * packed.element_size()
                    if self._can_cache_in_ram(self._entry_bytes(key) + packed_bytes):
                        self._total_bytes -= self._entry_bytes(key)
                        self._packed_entries[key] = packed
                        self._packed_entries.move_to_end(key)
                        self._total_bytes += self._entry_bytes(key)
                        self._evict_if_needed_locked(protect_key=key)
            return packed
        path = self._entry_path(key)
        if path is not None and path.is_file():
            loaded = torch.load(path, map_location="cpu", weights_only=True).contiguous()
            packed = self._pack_for_dma(loaded)
            new_bytes = packed.numel() * packed.element_size() + (
                loaded.numel() * loaded.element_size() if self.pack_mode != "packed" else 0
            )
            if self._can_cache_in_ram(new_bytes):
                with self._lock:
                    self._total_bytes -= self._entry_bytes(key)
                    if self.pack_mode != "packed":
                        self._entries[key] = loaded
                        self._entries.move_to_end(key)
                    self._packed_entries[key] = packed
                    self._packed_entries.move_to_end(key)
                    self._total_bytes += self._entry_bytes(key)
                    self._evict_if_needed_locked(protect_key=key)
            return packed
        return None

    def lookup_layout_by_hash(self, prompt_hash: str) -> PromptPICLayout | None:
        with self._lock:
            layout = self._layouts.get(prompt_hash)
            if layout is not None:
                return layout
        lpath = self._layout_path(prompt_hash)
        if lpath is not None and lpath.is_file():
            raw = json.loads(lpath.read_text())
            layout = PromptPICLayout(
                prompt_hash=raw["prompt_hash"],
                prompt_len=int(raw["prompt_len"]),
                prefix_end=int(raw["prefix_end"]),
                spans=tuple(CachedSpan(**s) for s in raw["spans"]),
            )
            with self._lock:
                self._layouts[prompt_hash] = layout
            return layout
        return None

    def register_layout(self, token_ids: Sequence[int], spans: Sequence[CachedSpan], prefix_end: int) -> PromptPICLayout:
        """Register an exact PIC assembly layout for a prompt token sequence."""
        p_hash = content_hash(token_ids, namespace="prompt")
        layout = PromptPICLayout(
            prompt_hash=p_hash,
            prompt_len=len(token_ids),
            prefix_end=int(prefix_end),
            spans=tuple(spans),
        )
        with self._lock:
            self._layouts[p_hash] = layout
        lpath = self._layout_path(p_hash)
        if lpath is not None:
            payload = {
                "prompt_hash": layout.prompt_hash,
                "prompt_len": layout.prompt_len,
                "prefix_end": layout.prefix_end,
                "spans": [
                    {"start": s.start, "end": s.end, "key": s.key, "namespace": s.namespace, "kind": s.kind}
                    for s in layout.spans
                ],
            }
            tmp = lpath.with_suffix(f".{os.getpid()}.{threading.get_ident()}.json.tmp")
            tmp.write_text(json.dumps(payload))
            tmp.replace(lpath)
        return layout

    def lookup_layout(self, token_ids: Sequence[int]) -> PromptPICLayout | None:
        p_hash = content_hash(token_ids, namespace="prompt")
        return self.lookup_layout_by_hash(p_hash)

    def assemble_prefix_kv(self, layout: PromptPICLayout) -> torch.Tensor:
        """Assemble contiguous ``[L, 2, prefix_end, H_kv, D]`` CPU tensor for ``layout``."""
        pieces: list[torch.Tensor] = []
        cursor = 0
        for span in layout.spans:
            if span.start >= layout.prefix_end:
                break
            if span.start != cursor:
                raise RuntimeError(
                    f"PIC layout gap at token {cursor} (next span starts at {span.start})"
                )
            kv = self.get(span.key)
            if kv is None:
                raise KeyError(f"Missing cached KV entry {span.key} ({span.kind}, {span.namespace})")
            take = min(span.end, layout.prefix_end) - span.start
            if kv.shape[2] < take:
                raise RuntimeError(
                    f"Cached KV length {kv.shape[2]} < required {take} for {span.key}"
                )
            pieces.append(kv[:, :, :take])
            cursor += take
        if cursor != layout.prefix_end:
            raise RuntimeError(f"Assembled {cursor} tokens != expected prefix_end {layout.prefix_end}")
        return torch.cat(pieces, dim=2) if len(pieces) > 1 else pieces[0]

    def preload_all(self, *, max_workers: int = 4) -> int:
        """Warm all persisted KV entries and layouts from disk into (pinned) CPU RAM."""
        if self.storage_dir is None or not self.storage_dir.is_dir():
            return 0
        kv_files = sorted(self.storage_dir.glob("kv_*.pt"))
        # Estimate budget before parallel loading so we don't thrash beyond max_memory_bytes
        selected_keys: list[str] = []
        est_bytes = self._total_bytes
        mult = 2 if self.pack_mode == "both" else 1
        for p in kv_files:
            if self.max_memory_bytes is not None and est_bytes >= self.max_memory_bytes:
                break
            selected_keys.append(p.stem.removeprefix("kv_"))
            est_bytes += p.stat().st_size * mult

        loader_fn = self.get_packed if self.pack_mode == "packed" else self.get
        count = 0
        if max_workers > 1 and len(selected_keys) > 4:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                for res in pool.map(loader_fn, selected_keys):
                    if res is not None:
                        count += 1
        else:
            for key in selected_keys:
                if loader_fn(key) is not None:
                    count += 1

        for p in sorted(self.storage_dir.glob("layout_*.json")):
            p_hash = p.stem.removeprefix("layout_")
            with self._lock:
                if p_hash not in self._layouts:
                    raw = json.loads(p.read_text())
                    self._layouts[p_hash] = PromptPICLayout(
                        prompt_hash=raw["prompt_hash"],
                        prompt_len=int(raw["prompt_len"]),
                        prefix_end=int(raw["prefix_end"]),
                        spans=tuple(CachedSpan(**s) for s in raw["spans"]),
                    )
        return count

    @property
    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "num_entries": max(len(self._entries), len(self._packed_entries)),
                "num_layouts": len(self._layouts),
                "total_bytes": self._total_bytes,
            }


def _detect_kv_layout(kv_cache: torch.Tensor) -> str:
    """Detect vLLM per-layer GPU KV cache tensor layout.

    Returns:
        - ``"b_h_n_2d"`` for vLLM >=0.34 unified 4D layout
          ``[num_blocks, num_kv_heads, block_size, 2 * head_dim]``
        - ``"kv_first"`` for ``[2, num_blocks, block_size, num_kv_heads, head_dim]``
        - ``"block_first"`` for ``[num_blocks, 2, block_size, num_kv_heads, head_dim]``
    """
    if kv_cache.ndim == 4:
        return "b_h_n_2d"
    if kv_cache.ndim != 5:
        raise ValueError(f"Unsupported vLLM kv_cache ndim={kv_cache.ndim}, shape={tuple(kv_cache.shape)}")
    if kv_cache.shape[0] == 2:
        return "kv_first"
    if kv_cache.shape[1] == 2:
        return "block_first"
    raise ValueError(f"Cannot infer KV axis from kv_cache shape {tuple(kv_cache.shape)}")


def scatter_kv_to_vllm_blocks(
    assembled_kv: torch.Tensor,
    kv_caches_by_layer: Sequence[torch.Tensor],
    block_ids: Sequence[int],
    block_size: int,
    num_tokens: int,
    *,
    start_token: int = 0,
) -> None:
    """Write ``assembled_kv`` ``[L, 2, T, H_kv, D]`` into vLLM GPU PagedAttention blocks for ``[start_token, num_tokens)``."""
    if num_tokens <= start_token:
        return
    if assembled_kv.shape[0] != len(kv_caches_by_layer):
        raise ValueError(
            f"Layer count mismatch: store has {assembled_kv.shape[0]}, vLLM has {len(kv_caches_by_layer)}"
        )
    device = kv_caches_by_layer[0].device
    dtype = kv_caches_by_layer[0].dtype
    layout = _detect_kv_layout(kv_caches_by_layer[0])

    # Build flat slot indices on GPU once for all layers strictly for [start_token, num_tokens)
    slots = [block_ids[p // block_size] * block_size + (p % block_size) for p in range(start_token, num_tokens)]
    slot_tensor = torch.tensor(slots, dtype=torch.long, device=device)

    # Single async H2D transfer for all layers together, then zero-copy scatter per layer
    gpu_kv = assembled_kv[:, :, start_token:num_tokens].to(device=device, dtype=dtype, non_blocking=True)
    block_idx = slot_tensor // block_size
    block_off = slot_tensor % block_size
    if layout == "b_h_n_2d":
        # Pack K and V once for all layers: [L, T, H_kv, 2 * D]
        gpu_packed = torch.cat((gpu_kv[:, 0], gpu_kv[:, 1]), dim=-1)
        for layer_idx, layer_cache in enumerate(kv_caches_by_layer):
            layer_cache[block_idx, :, block_off, :] = gpu_packed[layer_idx]
    elif layout == "kv_first":
        for layer_idx, layer_cache in enumerate(kv_caches_by_layer):
            flat = layer_cache.view(2, -1, layer_cache.shape[3], layer_cache.shape[4])
            flat[0].index_copy_(0, slot_tensor, gpu_kv[layer_idx, 0])
            flat[1].index_copy_(0, slot_tensor, gpu_kv[layer_idx, 1])
    else:
        for layer_idx, layer_cache in enumerate(kv_caches_by_layer):
            layer_cache[block_idx, 0, block_off] = gpu_kv[layer_idx, 0]
            layer_cache[block_idx, 1, block_off] = gpu_kv[layer_idx, 1]


def scatter_layout_to_vllm_blocks(
    store: ArtifactKVStore,
    layout: PromptPICLayout,
    kv_caches_by_layer: Sequence[torch.Tensor],
    block_ids: Sequence[int],
    block_size: int,
    num_tokens: int,
    *,
    start_token: int = 0,
    scatter_plan: "VLLMScatterPlan | None" = None,
) -> None:
    """Zero-CPU-cat pinned-DMA + fused Triton scatter of a PIC layout into vLLM GPU blocks.

    Skips tokens in ``[0, start_token)`` when vLLM's L1 prefix cache already matched them.
    """
    if num_tokens <= start_token:
        return
    device = kv_caches_by_layer[0].device
    dtype = kv_caches_by_layer[0].dtype
    layout_kind = _detect_kv_layout(kv_caches_by_layer[0])

    if layout_kind != "b_h_n_2d":
        assembled = store.assemble_prefix_kv(layout)
        scatter_kv_to_vllm_blocks(
            assembled, kv_caches_by_layer, block_ids, block_size, num_tokens, start_token=start_token
        )
        return

    # Precompute block_idx / block_off arrays once on GPU for [start_token, num_tokens)
    n_blocks = (num_tokens + block_size - 1) // block_size
    used_blocks = torch.tensor(block_ids[:n_blocks], dtype=torch.long, device=device)
    token_pos = torch.arange(start_token, num_tokens, dtype=torch.long, device=device)
    block_idx = used_blocks[token_pos // block_size]
    block_off = token_pos % block_size

    use_triton = scatter_plan is not None and scatter_plan.matches(kv_caches_by_layer)

    # Stream each pre-packed pinned CPU span directly over PCIe DMA -> GPU (zero CPU torch.cat!)
    for span in layout.spans:
        if span.start >= num_tokens:
            break
        if span.end <= start_token:
            continue
        seg_start = max(span.start, start_token)
        seg_end = min(span.end, num_tokens)
        if seg_end <= seg_start:
            continue
        local_lo = seg_start - span.start
        local_hi = seg_end - span.start

        packed_cpu = store.get_packed(span.key)
        if packed_cpu is None:
            raise KeyError(f"Missing cached KV entry {span.key} ({span.kind}, {span.namespace})")
        # packed_cpu is token-first [T, L, H_kv, 2*D]: any slice [lo:hi] stays contiguous & pinned!
        src = packed_cpu[local_lo:local_hi] if (local_lo > 0 or local_hi < packed_cpu.shape[0]) else packed_cpu
        gpu_span = src.to(device=device, non_blocking=True)
        if gpu_span.dtype != dtype:
            gpu_span = gpu_span.to(dtype=dtype)

        rel_lo = seg_start - start_token
        rel_hi = seg_end - start_token
        b_slice = block_idx[rel_lo:rel_hi]
        o_slice = block_off[rel_lo:rel_hi]
        if use_triton:
            scatter_plan.scatter(gpu_span, b_slice, o_slice, token_first=True)  # type: ignore[union-attr]
        else:
            for layer_idx, layer_cache in enumerate(kv_caches_by_layer):
                layer_cache[b_slice, :, o_slice, :] = gpu_span[:, layer_idx]


def scatter_batch_layouts_to_vllm_blocks(
    store: ArtifactKVStore,
    items: Sequence[tuple[PromptPICLayout, Sequence[int], int, int]],
    kv_caches_by_layer: Sequence[torch.Tensor],
    block_size: int,
    *,
    scatter_plan: "VLLMScatterPlan | None" = None,
) -> None:
    """Batched multi-request scatter into vLLM blocks with single GPU index build + Triton kernel.

    Each element of ``items`` is ``(layout, block_ids, start_token, num_tokens)``.
    """
    if not items:
        return
    if len(items) == 1:
        layout, b_ids, start_tok, num_toks = items[0]
        scatter_layout_to_vllm_blocks(
            store, layout, kv_caches_by_layer, b_ids, block_size, num_toks,
            start_token=start_tok, scatter_plan=scatter_plan,
        )
        return

    device = kv_caches_by_layer[0].device
    dtype = kv_caches_by_layer[0].dtype
    layout_kind = _detect_kv_layout(kv_caches_by_layer[0])
    if layout_kind != "b_h_n_2d":
        for layout, b_ids, start_tok, num_toks in items:
            scatter_layout_to_vllm_blocks(
                store, layout, kv_caches_by_layer, b_ids, block_size, num_toks,
                start_token=start_tok, scatter_plan=scatter_plan,
            )
        return

    # Collect all span slices and flat (block_idx, block_off) across the entire batch in ONE CPU pass
    all_b_idx: list[int] = []
    all_b_off: list[int] = []
    span_ops: list[tuple[torch.Tensor, int, int]] = []  # (cpu_slice, dst_offset, length)
    offset = 0
    for layout, b_ids, start_tok, num_toks in items:
        if num_toks <= start_tok:
            continue
        for span in layout.spans:
            if span.start >= num_toks:
                break
            if span.end <= start_tok:
                continue
            seg_start = max(span.start, start_tok)
            seg_end = min(span.end, num_toks)
            if seg_end <= seg_start:
                continue
            local_lo = seg_start - span.start
            local_hi = seg_end - span.start
            packed_cpu = store.get_packed(span.key)
            if packed_cpu is None:
                raise KeyError(f"Missing cached KV entry {span.key} ({span.kind}, {span.namespace})")
            src = packed_cpu[local_lo:local_hi] if (local_lo > 0 or local_hi < packed_cpu.shape[0]) else packed_cpu
            span_len = seg_end - seg_start
            for p in range(seg_start, seg_end):
                all_b_idx.append(b_ids[p // block_size])
                all_b_off.append(p % block_size)
            span_ops.append((src, offset, span_len))
            offset += span_len

    if not span_ops:
        return

    block_idx = torch.tensor(all_b_idx, dtype=torch.long, device=device)
    block_off = torch.tensor(all_b_off, dtype=torch.long, device=device)
    use_triton = scatter_plan is not None and scatter_plan.matches(kv_caches_by_layer)

    for src, dst_off, span_len in span_ops:
        gpu_span = src.to(device=device, non_blocking=True)
        if gpu_span.dtype != dtype:
            gpu_span = gpu_span.to(dtype=dtype)
        b_slice = block_idx[dst_off:dst_off + span_len]
        o_slice = block_off[dst_off:dst_off + span_len]
        if use_triton:
            scatter_plan.scatter(gpu_span, b_slice, o_slice, token_first=True)  # type: ignore[union-attr]
        else:
            for layer_idx, layer_cache in enumerate(kv_caches_by_layer):
                layer_cache[b_slice, :, o_slice, :] = gpu_span[:, layer_idx]


def gather_kv_from_vllm_blocks(
    kv_caches_by_layer: Sequence[torch.Tensor],
    block_ids: Sequence[int],
    block_size: int,
    num_tokens: int,
) -> torch.Tensor:
    """Extract ``[L, 2, T, H_kv, D]`` CPU tensor from vLLM GPU PagedAttention blocks."""
    device = kv_caches_by_layer[0].device
    layout = _detect_kv_layout(kv_caches_by_layer[0])

    n_full_blocks = num_tokens // block_size
    rem = num_tokens % block_size
    slots: list[int] = []
    for b_idx in range(n_full_blocks):
        base = block_ids[b_idx] * block_size
        slots.extend(range(base, base + block_size))
    if rem:
        base = block_ids[n_full_blocks] * block_size
        slots.extend(range(base, base + rem))
    slot_tensor = torch.tensor(slots, dtype=torch.long, device=device)
    block_idx = slot_tensor // block_size
    block_off = slot_tensor % block_size

    layers = []
    for layer_cache in kv_caches_by_layer:
        if layout == "b_h_n_2d":
            head_dim = layer_cache.shape[3] // 2
            kv_packed = layer_cache[block_idx, :, block_off, :]  # [T, H_kv, 2 * D]
            k, v = kv_packed.split(head_dim, dim=-1)
        elif layout == "kv_first":
            flat = layer_cache.view(2, -1, layer_cache.shape[3], layer_cache.shape[4])
            k = flat[0].index_select(0, slot_tensor)
            v = flat[1].index_select(0, slot_tensor)
        else:
            k = layer_cache[block_idx, 0, block_off]
            v = layer_cache[block_idx, 1, block_off]
        layers.append(torch.stack((k, v), dim=0))
    return torch.stack(layers, dim=0).cpu().contiguous()


def _flat_sglang_layer_view(buf: torch.Tensor) -> torch.Tensor:
    """Return a zero-copy 3D view ``[num_slots, H_kv, D]`` of an SGLang KV buffer."""
    if buf.ndim == 3:
        return buf
    if buf.ndim == 4:
        return buf.view(-1, buf.shape[-2], buf.shape[-1])
    raise ValueError(f"Unsupported SGLang KV buffer shape: {tuple(buf.shape)}")


def scatter_kv_to_sglang_pool(
    assembled_kv: torch.Tensor,
    k_buffers: Sequence[torch.Tensor],
    v_buffers: Sequence[torch.Tensor],
    kv_indices: torch.Tensor | Sequence[int],
    num_tokens: int | None = None,
) -> None:
    """Write ``assembled_kv`` ``[L, 2, T, H_kv, D]`` into SGLang ``MHATokenToKVPool`` buffers."""
    if len(k_buffers) != len(v_buffers):
        raise ValueError(f"k_buffers ({len(k_buffers)}) != v_buffers ({len(v_buffers)})")
    if assembled_kv.shape[0] != len(k_buffers):
        raise ValueError(
            f"Layer count mismatch: store has {assembled_kv.shape[0]}, SGLang has {len(k_buffers)}"
        )
    if num_tokens is None:
        num_tokens = int(assembled_kv.shape[2])
    if num_tokens <= 0:
        return

    device = k_buffers[0].device
    dtype = k_buffers[0].dtype
    if isinstance(kv_indices, torch.Tensor):
        idx = kv_indices[:num_tokens].to(device=device, dtype=torch.long, non_blocking=True)
    else:
        idx = torch.tensor(list(kv_indices)[:num_tokens], dtype=torch.long, device=device)

    gpu_kv = assembled_kv[:, :, :num_tokens].to(device=device, dtype=dtype, non_blocking=True)
    for layer_idx in range(len(k_buffers)):
        k_flat = _flat_sglang_layer_view(k_buffers[layer_idx])
        v_flat = _flat_sglang_layer_view(v_buffers[layer_idx])
        k_flat.index_copy_(0, idx, gpu_kv[layer_idx, 0])
        v_flat.index_copy_(0, idx, gpu_kv[layer_idx, 1])


def scatter_layout_to_sglang_pool(
    store: ArtifactKVStore,
    layout: PromptPICLayout,
    k_buffers: Sequence[torch.Tensor],
    v_buffers: Sequence[torch.Tensor],
    kv_indices: torch.Tensor | Sequence[int],
    num_tokens: int,
    *,
    start_token: int = 0,
    scatter_plan: "SGLangScatterPlan | None" = None,
) -> None:
    """Zero-CPU-cat pinned-DMA + fused Triton scatter of a PIC layout into SGLang KV buffers.

    Skips tokens in ``[0, start_token)`` when SGLang's RadixCache already holds them on GPU.
    """
    if num_tokens <= start_token:
        return
    if len(k_buffers) != len(v_buffers):
        raise ValueError(f"k_buffers ({len(k_buffers)}) != v_buffers ({len(v_buffers)})")

    device = k_buffers[0].device
    dtype = k_buffers[0].dtype
    if isinstance(kv_indices, torch.Tensor):
        idx = kv_indices[:num_tokens].to(device=device, dtype=torch.long, non_blocking=True)
    else:
        idx = torch.tensor(list(kv_indices)[:num_tokens], dtype=torch.long, device=device)

    use_triton = scatter_plan is not None and scatter_plan.matches(k_buffers, v_buffers)
    k_views = None if use_triton else [_flat_sglang_layer_view(b) for b in k_buffers]
    v_views = None if use_triton else [_flat_sglang_layer_view(b) for b in v_buffers]

    for span in layout.spans:
        if span.start >= num_tokens:
            break
        if span.end <= start_token:
            continue
        seg_start = max(span.start, start_token)
        seg_end = min(span.end, num_tokens)
        if seg_end <= seg_start:
            continue
        local_lo = seg_start - span.start
        local_hi = seg_end - span.start

        kv_cpu = store.get(span.key)
        if kv_cpu is None:
            raise KeyError(f"Missing cached KV entry {span.key} ({span.kind}, {span.namespace})")
        need_slice = local_lo > 0 or local_hi < kv_cpu.shape[2]
        if need_slice and kv_cpu.is_pinned():
            # Preserve contiguous pinned async DMA, then zero-copy slice on GPU so [0, start_token) is never touched
            gpu_full = kv_cpu.to(device=device, non_blocking=True)
            gpu_span = gpu_full[:, :, local_lo:local_hi]
        else:
            src = kv_cpu[:, :, local_lo:local_hi] if need_slice else kv_cpu
            gpu_span = src.to(device=device, non_blocking=True)
        if gpu_span.dtype != dtype:
            gpu_span = gpu_span.to(dtype=dtype)
        idx_slice = idx[seg_start:seg_end]
        if use_triton:
            scatter_plan.scatter(gpu_span, idx_slice)  # type: ignore[union-attr]
        else:
            assert k_views is not None and v_views is not None
            for layer_idx in range(len(k_views)):
                k_views[layer_idx].index_copy_(0, idx_slice, gpu_span[layer_idx, 0])
                v_views[layer_idx].index_copy_(0, idx_slice, gpu_span[layer_idx, 1])


def gather_kv_from_sglang_pool(
    k_buffers: Sequence[torch.Tensor],
    v_buffers: Sequence[torch.Tensor],
    kv_indices: torch.Tensor | Sequence[int],
    num_tokens: int | None = None,
) -> torch.Tensor:
    """Extract ``[L, 2, T, H_kv, D]`` CPU tensor from SGLang ``MHATokenToKVPool`` buffers."""
    if len(k_buffers) != len(v_buffers):
        raise ValueError(f"k_buffers ({len(k_buffers)}) != v_buffers ({len(v_buffers)})")
    device = k_buffers[0].device
    if isinstance(kv_indices, torch.Tensor):
        idx = kv_indices if num_tokens is None else kv_indices[:num_tokens]
        idx = idx.to(device=device, dtype=torch.long, non_blocking=True)
    else:
        seq = list(kv_indices) if num_tokens is None else list(kv_indices)[:num_tokens]
        idx = torch.tensor(seq, dtype=torch.long, device=device)

    layers = []
    for k_buf, v_buf in zip(k_buffers, v_buffers):
        k_flat = _flat_sglang_layer_view(k_buf)
        v_flat = _flat_sglang_layer_view(v_buf)
        k = k_flat.index_select(0, idx)
        v = v_flat.index_select(0, idx)
        layers.append(torch.stack((k, v), dim=0))
    return torch.stack(layers, dim=0).cpu().contiguous()
