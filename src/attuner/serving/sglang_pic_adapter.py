"""Native zero-fork SGLang RadixCache integration for PIC + Attuner serving.

Hooks into SGLang's ``RadixCache`` + ``MHATokenToKVPool`` lifecycle so stock SGLang
runs native FlashInfer / FlashAttention / TritonAttention + RadixAttention + CUDA Graphs
while injecting independently pre-computed base-model artifact KV caches from
``ArtifactKVStore`` with **0% artifact recomputation**.

Supports both serving topologies out of the box:
1. **Merged HF weights**: Offline KV pre-computation uses unmodified base ``Qwen3-4B``;
   online SGLang engine serves ``Qwen3-4B-Attuner-Merged`` with 0% LoRA overhead.
2. **Single-Engine Dynamic PEFT LoRA**: One SGLang engine with ``enable_lora=True``
   builds cold artifact KV with ``lora_path=None`` and serves online PIC+Attuner
   requests with ``lora_path="attuner"``.

Because ``ArtifactKVStore`` uses an engine-agnostic ``[L, 2, T, H_kv, D]`` format,
artifact KV caches built by vLLM or SGLang are 100% interchangeable.
"""
from __future__ import annotations

import contextlib
import json
import os
import sys
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import torch

from .kv_store import (
    ArtifactKVStore,
    PromptPICLayout,
    content_hash,
    gather_kv_from_sglang_pool,
    scatter_layout_to_sglang_pool,
)
from .triton_kv_kernels import SGLangScatterPlan

BOOTSTRAP_DIR = Path(__file__).resolve().parent / "_sglang_bootstrap"

_HOOK_INSTALLED = False


@dataclass(frozen=True)
class SGLangPICConfig:
    """Runtime configuration for ``AttunerPICRadixCache`` (propagated via env vars)."""

    kv_store_dir: str
    mode: str = "load"  # "load" | "save" | "both"
    save_namespace: str = "artifact_base"
    pin_memory: bool = True
    preload_ram: bool = True
    max_memory_gb: float | None = None

    def to_env(self) -> dict[str, str]:
        env = {
            "ATTUNER_SGLANG_PIC_ENABLE": "1",
            "ATTUNER_SGLANG_KV_STORE_DIR": str(self.kv_store_dir),
            "ATTUNER_SGLANG_PIC_MODE": self.mode,
            "ATTUNER_SGLANG_SAVE_NAMESPACE": self.save_namespace,
            "ATTUNER_SGLANG_PIN_MEMORY": "1" if self.pin_memory else "0",
            "ATTUNER_SGLANG_PRELOAD_RAM": "1" if self.preload_ram else "0",
        }
        if self.max_memory_gb is not None:
            env["ATTUNER_SGLANG_MAX_MEMORY_GB"] = str(self.max_memory_gb)
        return env

    @classmethod
    def from_env(cls) -> "SGLangPICConfig":
        raw_gb = os.environ.get("ATTUNER_SGLANG_MAX_MEMORY_GB")
        return cls(
            kv_store_dir=os.environ.get("ATTUNER_SGLANG_KV_STORE_DIR", "/tmp/attuner_pic_kv_store"),
            mode=os.environ.get("ATTUNER_SGLANG_PIC_MODE", "load"),
            save_namespace=os.environ.get("ATTUNER_SGLANG_SAVE_NAMESPACE", "artifact_base"),
            pin_memory=os.environ.get("ATTUNER_SGLANG_PIN_MEMORY", "1") != "0",
            preload_ram=os.environ.get("ATTUNER_SGLANG_PRELOAD_RAM", "1") != "0",
            max_memory_gb=float(raw_gb) if raw_gb else None,
        )


def build_sglang_pic_env(cfg: SGLangPICConfig, base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Return environment dict that enables ``AttunerPICRadixCache`` in spawned SGLang workers."""
    env = dict(os.environ if base_env is None else base_env)
    env.update(cfg.to_env())

    # Ensure both the bootstrap sitecustomize dir and attuner's src root are on PYTHONPATH
    src_root = str(Path(__file__).resolve().parents[2])
    boot_str = str(BOOTSTRAP_DIR)
    existing = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    parts: list[str] = []
    for p in (boot_str, src_root, *existing):
        if p and p not in parts:
            parts.append(p)
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


@contextlib.contextmanager
def sglang_pic_env(cfg: SGLangPICConfig) -> Iterator[None]:
    """Temporarily set env vars & PYTHONPATH so spawned ``sgl.Engine`` workers enable PIC."""
    old_env = os.environ.copy()
    new_env = build_sglang_pic_env(cfg, old_env)
    os.environ.clear()
    os.environ.update(new_env)
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(old_env)


def _extract_kv_buffers(token_to_kv_pool: Any) -> tuple[Sequence[torch.Tensor], Sequence[torch.Tensor]]:
    """Extract per-layer ``(k_buffers, v_buffers)`` from SGLang's ``MHATokenToKVPool``."""
    k_buf = getattr(token_to_kv_pool, "k_buffer", None)
    v_buf = getattr(token_to_kv_pool, "v_buffer", None)
    if k_buf is not None and v_buf is not None:
        return k_buf, v_buf
    # Fallback to get_key_buffer / get_value_buffer interface
    layer_num = int(getattr(token_to_kv_pool, "layer_num", 0))
    if layer_num > 0 and hasattr(token_to_kv_pool, "get_key_buffer"):
        ks = [token_to_kv_pool.get_key_buffer(i) for i in range(layer_num)]
        vs = [token_to_kv_pool.get_value_buffer(i) for i in range(layer_num)]
        return ks, vs
    raise RuntimeError(f"Unsupported SGLang token_to_kv_pool type: {type(token_to_kv_pool).__name__}")


def _unwrap_key(key_or_params: Any) -> tuple[list[int], Any, bool]:
    """Handle both SGLang ``MatchPrefixParams`` / ``RadixKey`` and legacy ``list[int]`` keys.

    Returns ``(token_ids, raw_key_obj, is_params_wrapper)``.
    """
    is_params = hasattr(key_or_params, "key") and not isinstance(key_or_params, (list, tuple))
    raw_key = key_or_params.key if is_params else key_or_params
    if hasattr(raw_key, "token_ids"):
        token_ids = list(raw_key.token_ids)
    else:
        token_ids = list(raw_key)
    return token_ids, raw_key, is_params


def _slice_key(raw_key: Any, length: int) -> Any:
    """Slice either a ``RadixKey`` (preserving ``extra_key``/``cache_salt``) or a raw list."""
    if hasattr(raw_key, "token_ids"):
        sliced_ids = list(raw_key.token_ids[:length])
        # Try RadixKey slice protocol first, then constructor fallback
        try:
            return raw_key[:length]
        except Exception:
            cls = type(raw_key)
            kwargs: dict[str, Any] = {}
            for attr in ("extra_key", "cache_salt", "request_cache_salt", "is_bigram", "media_identity"):
                if hasattr(raw_key, attr):
                    kwargs[attr] = getattr(raw_key, attr)
            try:
                return cls(token_ids=sliced_ids, **kwargs)
            except TypeError:
                extra_key = getattr(raw_key, "extra_key", None)
                return cls(sliced_ids, extra_key)
    return list(raw_key[:length])


def _matched_length(match_result: Any) -> int:
    """Extract matched GPU token count from SGLang ``MatchResult`` (across 0.4–1.0+)."""
    dev_prefix_len = getattr(match_result, "device_prefix_len", None)
    if dev_prefix_len is not None:
        return int(dev_prefix_len)
    dev_idx = getattr(match_result, "device_indices", None)
    if dev_idx is not None:
        return int(len(dev_idx))
    if isinstance(match_result, tuple) and len(match_result) > 0:
        return int(len(match_result[0]))
    return 0


def _alloc_kv_slots(cache: Any, num_tokens: int) -> tuple[torch.Tensor | None, bool]:
    """Allocate ``num_tokens`` physical KV slots from SGLang's allocator, evicting LRU if needed.

    Returns ``(kv_indices, did_evict)``.
    """
    allocator = cache.token_to_kv_pool_allocator
    kv_indices = allocator.alloc(num_tokens)
    if kv_indices is not None:
        return kv_indices, False
    if hasattr(cache, "evict"):
        try:
            from sglang.srt.mem_cache.base_prefix_cache import EvictParams

            cache.evict(EvictParams(num_tokens=num_tokens))
        except (ImportError, TypeError):
            cache.evict(num_tokens)
        kv_indices = allocator.alloc(num_tokens)
        return kv_indices, True
    return None, False


def _get_kv_pool(cache: Any) -> Any:
    """Obtain the underlying ``MHATokenToKVPool`` from a ``RadixCache`` / ``UnifiedRadixCache``."""
    allocator = getattr(cache, "token_to_kv_pool_allocator", None)
    if allocator is not None:
        if hasattr(allocator, "get_kvcache"):
            return allocator.get_kvcache()
        if hasattr(allocator, "kvcache"):
            return allocator.kvcache
    if hasattr(cache, "token_to_kv_pool"):
        return cache.token_to_kv_pool
    raise RuntimeError("Cannot locate SGLang TokenToKVPool from RadixCache instance")


def _insert_into_radix(cache: Any, prefix_key: Any, kv_indices: torch.Tensor) -> int:
    """Insert ``(prefix_key, kv_indices)`` into ``RadixCache`` / ``UnifiedRadixCache`` and return overlap len."""
    # SGLang 1.0+: insert(InsertParams(key=..., value=...)) -> InsertResult(prefix_len=...)
    try:
        from sglang.srt.mem_cache.base_prefix_cache import InsertParams

        res = cache.insert(InsertParams(key=prefix_key, value=kv_indices))
    except (ImportError, TypeError):
        # Legacy SGLang 0.4/0.5 or test mocks: insert(key, value)
        res = cache.insert(prefix_key, kv_indices)

    if hasattr(res, "prefix_len"):
        return int(res.prefix_len)
    if isinstance(res, tuple):
        return int(res[0])
    return int(res) if res is not None else 0


def _req_pool_idx(req: Any) -> int | None:
    """Extract request's row index in ``req_to_token_pool`` (supports SGLang 1.0 ``req.kv`` and legacy)."""
    kv_state = getattr(req, "kv", None)
    if kv_state is not None and getattr(kv_state, "req_pool_idx", None) is not None:
        return int(kv_state.req_pool_idx)
    idx = getattr(req, "req_pool_idx", None)
    return int(idx) if idx is not None else None


class _AttunerPICState:
    """Per-tree_cache PIC state (stored in a WeakKeyDictionary so slotted classes work cleanly)."""

    def __init__(self, cfg: SGLangPICConfig | None = None) -> None:
        self.cfg = cfg or SGLangPICConfig.from_env()
        max_mem_bytes = (
            int(self.cfg.max_memory_gb * (1024 ** 3))
            if self.cfg.max_memory_gb is not None
            else None
        )
        self.store = ArtifactKVStore(
            self.cfg.kv_store_dir,
            pin_memory=self.cfg.pin_memory,
            pack_mode="split",
            max_memory_bytes=max_mem_bytes,
        )
        self._scatter_plan: SGLangScatterPlan | None = None
        self._meta_validated = False
        if self.cfg.preload_ram and self.cfg.mode in ("load", "both"):
            loaded = self.store.preload_all()
            print(
                f"[AttunerPICRadixCache] Preloaded {loaded} KV entries into "
                f"{'pinned ' if self.store.pin_memory else ''}CPU RAM "
                f"(mode={self.cfg.mode}, dir={self.cfg.kv_store_dir})",
                file=sys.stderr,
                flush=True,
            )
            if loaded == 0 and self.cfg.mode == "load":
                print(
                    f"[AttunerPICRadixCache] Warning: 0 KV entries preloaded from {self.cfg.kv_store_dir}; "
                    "populate the store and register prompt layouts before serving for PIC hits.",
                    file=sys.stderr,
                    flush=True,
                )

    def all_spans_ready(self, layout: PromptPICLayout, injectable: int) -> bool:
        for span in layout.spans:
            if span.start >= injectable:
                break
            if not self.store.has(span.key):
                return False
        return True

    def _ensure_meta_validated(self, k_bufs: Sequence[torch.Tensor]) -> None:
        if self._meta_validated or not k_bufs:
            return
        first = k_bufs[0]
        self.store.validate_or_write_meta(
            num_layers=len(k_bufs),
            num_kv_heads=int(first.shape[-2]),
            head_dim=int(first.shape[-1]),
            dtype=str(first.dtype).removeprefix("torch."),
            tp_size=1,
        )
        self._meta_validated = True

    def maybe_inject(self, cache: Any, key_or_params: Any, orig_result: Any) -> bool:
        """Try to inject missing PIC prefix into ``cache``.

        Returns ``True`` whenever the caller MUST re-run ``match_prefix`` (either because
        new PIC slots were inserted or because an eviction mutated the radix tree).
        """
        if self.cfg.mode not in ("load", "both") or getattr(cache, "disable", False):
            return False
        token_ids, raw_key, _ = _unwrap_key(key_or_params)
        if len(token_ids) <= 1:
            return False

        layout = self.store.lookup_layout(token_ids)
        if layout is None or layout.prefix_end <= 0:
            return False

        page_size = max(1, int(getattr(cache, "page_size", 1)))
        max_len = len(token_ids) - 1
        key_limit = getattr(raw_key, "limit", None)
        if key_limit is None:
            key_limit = getattr(key_or_params, "limit", None)
        if key_limit is not None:
            max_len = min(max_len, int(key_limit))
        injectable = min(layout.prefix_end, max_len)
        injectable = (injectable // page_size) * page_size
        orig_len = _matched_length(orig_result)
        if injectable <= orig_len:
            return False
        if not self.all_spans_ready(layout, injectable):
            return False

        kv_indices, did_evict = _alloc_kv_slots(cache, injectable)
        if kv_indices is None:
            # Eviction may have invalidated nodes referenced by orig_result; force re-match if evicted
            return did_evict

        kv_pool = _get_kv_pool(cache)
        k_bufs, v_bufs = _extract_kv_buffers(kv_pool)
        self._ensure_meta_validated(k_bufs)
        if self._scatter_plan is None or not self._scatter_plan.matches(k_bufs, v_bufs):
            self._scatter_plan = SGLangScatterPlan(k_bufs, v_bufs)
        # Skip DMA & scatter for [0, orig_len) when RadixCache already holds those slots (and wasn't evicted)
        start_tok = 0 if did_evict else orig_len
        scatter_layout_to_sglang_pool(
            self.store,
            layout,
            k_bufs,
            v_bufs,
            kv_indices,
            injectable,
            start_token=start_tok,
            scatter_plan=self._scatter_plan,
        )

        prefix_key = _slice_key(raw_key, injectable)
        existing_len = _insert_into_radix(cache, prefix_key, kv_indices)
        # SGLang 1.0 UnifiedRadixCache (tree_core) frees overlapping prefix slots internally
        # via _apply_cache_actions; only legacy RadixCache requires manual freeing.
        if existing_len > 0 and not hasattr(cache, "tree_core"):
            cache.token_to_kv_pool_allocator.free(kv_indices[:existing_len])
        return True

    def maybe_save_req(
        self,
        cache: Any,
        req: Any,
        *,
        up_to: int | None = None,
        is_checkpoint: bool = False,
    ) -> None:
        if self.cfg.mode not in ("save", "both"):
            return
        token_ids = list(getattr(req, "origin_input_ids", ()))
        if not token_ids:
            return

        # Guard against saving incomplete chunked-prefill or aborted requests (across checkpoint / on_release / finish)
        if up_to is not None and int(up_to) < len(token_ids):
            return
        if getattr(req, "is_chunked", 0) or getattr(req, "is_aborted", False):
            return
        fill_ids = getattr(req, "fill_ids", None)
        if fill_ids is not None and len(fill_ids) < len(token_ids):
            return

        ns = self.cfg.save_namespace
        extra_key = getattr(req, "extra_key", None)
        explicit_save = bool(getattr(req, "attuner_save_chunk", False))
        if isinstance(extra_key, str) and extra_key.startswith("attuner_ns:"):
            ns = extra_key.removeprefix("attuner_ns:")
            explicit_save = True
        elif isinstance(extra_key, str) and extra_key == "attuner_save":
            explicit_save = True

        # In single-engine PEFT ("both") mode, only save explicitly marked build requests
        if self.cfg.mode == "both" and not explicit_save:
            return
        # Never pollute base artifact namespace with LoRA-adapted KV
        has_lora = getattr(req, "lora_path", None) is not None or getattr(req, "lora_id", None) is not None
        if ns == "artifact_base" and has_lora:
            return

        cache_key = content_hash(token_ids, namespace=ns)
        if self.store.has(cache_key):
            return

        req_pool_idx = _req_pool_idx(req)
        req_to_token_pool = getattr(cache, "req_to_token_pool", None)
        if req_pool_idx is None or req_to_token_pool is None:
            return
        if req_to_token_pool.req_to_token.shape[1] < len(token_ids):
            return
        kv_indices = req_to_token_pool.req_to_token[req_pool_idx, : len(token_ids)]
        kv_pool = _get_kv_pool(cache)
        k_bufs, v_bufs = _extract_kv_buffers(kv_pool)
        self._ensure_meta_validated(k_bufs)
        kv = gather_kv_from_sglang_pool(k_bufs, v_bufs, kv_indices, len(token_ids))
        self.store.put(cache_key, kv, persist=True)


_TREE_CACHE_STATES: dict[int, _AttunerPICState] = {}
_PATCHED_TREE_CLASSES: set[type] = set()


class AttunerPICRadixMixin:
    """Mixin adding position-independent KV store load/save to SGLang's ``RadixCache``."""

    def _init_attuner_pic(self, cfg: SGLangPICConfig | None = None) -> None:
        self._pic_state = _AttunerPICState(cfg)
        self._pic_cfg = self._pic_state.cfg
        self._pic_store = self._pic_state.store

    def _pic_maybe_inject(self, key_or_params: Any, orig_result: Any) -> bool:
        return self._pic_state.maybe_inject(self, key_or_params, orig_result)

    def _pic_maybe_save_req(self, req: Any, *, up_to: int | None = None, is_checkpoint: bool = False) -> None:
        self._pic_state.maybe_save_req(self, req, up_to=up_to, is_checkpoint=is_checkpoint)


_WRAPPED_CACHE_CLASSES: dict[type, type] = {}


def create_attuner_radix_cache_class(base_cls: type) -> type:
    """Dynamically build a subclass of ``base_cls`` (``RadixCache`` / ``UnifiedRadixCache``) with PIC load/save."""
    if base_cls in _WRAPPED_CACHE_CLASSES:
        return _WRAPPED_CACHE_CLASSES[base_cls]

    class AttunerPICRadixCache(AttunerPICRadixMixin, base_cls):  # type: ignore[valid-type, misc]
        _is_attuner_pic_radix = True

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pic_cfg = kwargs.pop("attuner_pic_config", None)
            super().__init__(*args, **kwargs)
            self._init_attuner_pic(pic_cfg)

        def match_prefix(self, key: Any, **kwargs: Any) -> Any:
            orig_res = super().match_prefix(key, **kwargs)
            if not getattr(self, "disable", False) and self._pic_maybe_inject(key, orig_res):
                return super().match_prefix(key, **kwargs)
            return orig_res

        def checkpoint(self, req: Any, *args: Any, **kwargs: Any) -> Any:
            up_to = kwargs.get("up_to", args[0] if args else None)
            self._pic_maybe_save_req(req, up_to=up_to, is_checkpoint=True)
            return super().checkpoint(req, *args, **kwargs)

        def on_release(self, req: Any, *args: Any, **kwargs: Any) -> Any:
            self._pic_maybe_save_req(req)
            return super().on_release(req, *args, **kwargs)

        def cache_finished_req(self, req: Any, *args: Any, **kwargs: Any) -> Any:
            self._pic_maybe_save_req(req)
            return super().cache_finished_req(req, *args, **kwargs)

    AttunerPICRadixCache.__name__ = f"AttunerPIC{base_cls.__name__}"
    AttunerPICRadixCache.__qualname__ = AttunerPICRadixCache.__name__
    _WRAPPED_CACHE_CLASSES[base_cls] = AttunerPICRadixCache
    return AttunerPICRadixCache


def _patch_tree_cache_class_methods(cls: type) -> None:
    """Idempotently wrap ``match_prefix``, ``checkpoint``, ``on_release``, and ``cache_finished_req`` on ``cls``."""
    if cls in _PATCHED_TREE_CLASSES or getattr(cls, "_is_attuner_pic_radix", False):
        return

    orig_match = cls.match_prefix

    def _wrapped_match_prefix(self: Any, *args: Any, **kwargs: Any) -> Any:
        orig_res = orig_match(self, *args, **kwargs)
        state = _TREE_CACHE_STATES.get(id(self))
        if state is not None:
            key_arg = args[0] if args else kwargs.get("params", kwargs.get("key"))
            if key_arg is not None and state.maybe_inject(self, key_arg, orig_res):
                return orig_match(self, *args, **kwargs)
        return orig_res

    cls.match_prefix = _wrapped_match_prefix

    for hook_name in ("checkpoint", "on_release", "cache_finished_req"):
        orig_fn = getattr(cls, hook_name, None)
        if orig_fn is None:
            continue

        def _make_save_wrapper(fn: Any, is_ckpt: bool):
            def _wrapped_save(self: Any, req: Any, *args: Any, **kwargs: Any) -> Any:
                state = _TREE_CACHE_STATES.get(id(self))
                if state is not None:
                    up_to = kwargs.get("up_to", args[0] if (is_ckpt and args) else None) if is_ckpt else None
                    state.maybe_save_req(self, req, up_to=up_to, is_checkpoint=is_ckpt)
                return fn(self, req, *args, **kwargs)

            return _wrapped_save

        setattr(cls, hook_name, _make_save_wrapper(orig_fn, hook_name == "checkpoint"))

    _PATCHED_TREE_CLASSES.add(cls)


def attach_attuner_pic_to_tree_cache(tree_cache: Any, cfg: SGLangPICConfig | None = None) -> Any:
    """Attach PIC load/save behavior onto any live SGLang ``BasePrefixCache`` (works with ``__slots__``)."""
    if tree_cache is None or getattr(tree_cache, "disable", False):
        return tree_cache
    tp_size = int(getattr(tree_cache, "tp_size", 1) or 1)
    if tp_size != 1:
        raise NotImplementedError(
            f"AttunerPICRadixCache currently supports tp_size=1 only (got {tp_size})"
        )
    key = id(tree_cache)
    if key in _TREE_CACHE_STATES:
        return tree_cache
    _patch_tree_cache_class_methods(type(tree_cache))
    _TREE_CACHE_STATES[key] = _AttunerPICState(cfg)
    try:
        weakref.finalize(tree_cache, _TREE_CACHE_STATES.pop, key, None)
    except TypeError:
        pass
    return tree_cache


def _install_sglang_q_only_lora_fix() -> None:
    """Allow SGLang's ``LoRAAdapter.normalize_qkv_proj`` to load Q-only PEFT adapters (Attuner).

    Stock SGLang 1.0 assumes ``v_proj`` is present whenever ``q_proj`` is targeted and uses
    ``zeros_like(weights[v_name])`` when ``k_proj`` is absent. Attuner only trains ``q_proj``,
    so we synthesize an exact-shape zero ``v_proj`` (respecting GQA ``num_kv_heads / num_q_heads``)
    before delegating to stock ``normalize_qkv_proj``.
    """
    try:
        import sglang.srt.lora.lora as lora_mod
    except ImportError:
        return
    adapter_cls = getattr(lora_mod, "LoRAAdapter", None)
    if adapter_cls is None or not hasattr(adapter_cls, "normalize_qkv_proj"):
        return
    orig_norm = adapter_cls.normalize_qkv_proj
    if getattr(orig_norm, "_is_attuner_q_only_wrapped", False):
        return

    def _wrapped_normalize_qkv_proj(self: Any, weight_names: list[str], weights: dict[str, torch.Tensor]) -> Any:
        has_q = any("q_proj" in n for n in weight_names)
        has_v = any("v_proj" in n for n in weight_names)
        if has_q and not has_v:
            hf_cfg = getattr(self, "base_hf_config", None) or getattr(getattr(self, "config", None), "hf_config", None)
            if hf_cfg is None:
                raise ValueError(
                    "Attuner Q-only LoRA hook cannot infer GQA head dimensions: "
                    "neither self.base_hf_config nor self.config.hf_config is available"
                )
            num_q = int(getattr(hf_cfg, "num_attention_heads", 0) or 0)
            num_kv = int(getattr(hf_cfg, "num_key_value_heads", num_q) or num_q)
            if num_q <= 0 or num_kv <= 0:
                raise ValueError(f"Invalid GQA head counts in HF config: num_q={num_q}, num_kv={num_kv}")
            extra_names: list[str] = []
            for wn in list(weight_names):
                if "q_proj" not in wn:
                    continue
                v_name = wn.replace("q_proj", "v_proj")
                q_w = weights[wn]
                if "lora_A" in wn:
                    v_w = torch.zeros_like(q_w)
                else:
                    if (q_w.shape[0] * num_kv) % num_q != 0:
                        raise ValueError(
                            f"Non-integer GQA V projection size for {wn}: "
                            f"q_out={q_w.shape[0]}, num_q={num_q}, num_kv={num_kv}"
                        )
                    kv_dim = (q_w.shape[0] * num_kv) // num_q
                    v_w = torch.zeros((kv_dim, *q_w.shape[1:]), dtype=q_w.dtype, device=q_w.device)
                weights[v_name] = v_w
                extra_names.append(v_name)
            weight_names = list(weight_names) + extra_names
        return orig_norm(self, weight_names, weights)

    _wrapped_normalize_qkv_proj._is_attuner_q_only_wrapped = True  # type: ignore[attr-defined]
    adapter_cls.normalize_qkv_proj = _wrapped_normalize_qkv_proj


def install_sglang_pic_hook() -> bool:
    """Install ``AttunerPICRadixCache`` and Q-only LoRA compatibility into stock SGLang (0.4–1.0+, idempotent)."""
    global _HOOK_INSTALLED
    if _HOOK_INSTALLED:
        return True

    _install_sglang_q_only_lora_fix()
    hooked_any = False

    # SGLang 1.0+: hook kv_cache_builder.build_kv_cache so RadixCache AND UnifiedRadixCache are both covered
    try:
        import sglang.srt.mem_cache.kv_cache_builder as kcb

        orig_build = kcb.build_kv_cache
        if not getattr(orig_build, "_is_attuner_pic_wrapped", False):

            def _wrapped_build_kv_cache(*args: Any, **kwargs: Any) -> Any:
                res = orig_build(*args, **kwargs)
                if hasattr(res, "tree_cache"):
                    attach_attuner_pic_to_tree_cache(res.tree_cache)
                return res

            _wrapped_build_kv_cache._is_attuner_pic_wrapped = True  # type: ignore[attr-defined]
            kcb.build_kv_cache = _wrapped_build_kv_cache
        hooked_any = True
    except ImportError:
        # Fallback for older SGLang (0.4/0.5): patch RadixCache class directly
        try:
            import sglang.srt.mem_cache.radix_cache as rc_mod

            base_cls = rc_mod.RadixCache
            if not getattr(base_cls, "_is_attuner_pic_radix", False):
                wrapped_cls = create_attuner_radix_cache_class(base_cls)
                rc_mod.RadixCache = wrapped_cls
                sched_mod = sys.modules.get("sglang.srt.managers.scheduler")
                if sched_mod is not None and getattr(sched_mod, "RadixCache", None) is base_cls:
                    sched_mod.RadixCache = wrapped_cls
            hooked_any = True
        except ImportError:
            pass

    _HOOK_INSTALLED = hooked_any
    return hooked_any


@dataclass(frozen=True)
class SGLangDeploymentSpec:
    """Configuration bundle for launching stock SGLang server with PIC + Attuner."""

    base_model: str
    mode: str = "merged"  # "merged" | "peft_lora"
    merged_model: str | None = None
    peft_adapter: str | None = None
    lora_name: str = "attuner"
    max_lora_rank: int = 8
    kv_store_dir: str = "/tmp/attuner_pic_kv_store"
    host: str = "0.0.0.0"
    port: int = 30000
    context_length: int = 8192
    mem_fraction_static: float = 0.80
    tp_size: int = 1
    page_size: int = 1
    max_memory_gb: float | None = None


def build_sglang_serve_command(spec: SGLangDeploymentSpec) -> tuple[list[str], dict[str, str]]:
    """Build ``python -m sglang.launch_server`` command and PIC bootstrap env vars."""
    if spec.tp_size != 1:
        raise NotImplementedError(
            f"AttunerPICRadixCache currently supports tp_size=1 only (got {spec.tp_size})"
        )
    if spec.mode == "merged":
        if not spec.merged_model:
            raise ValueError("merged_model is required when mode='merged'")
        served_model = spec.merged_model
    elif spec.mode == "peft_lora":
        if not spec.peft_adapter:
            raise ValueError("peft_adapter is required when mode='peft_lora'")
        served_model = spec.base_model
    else:
        raise ValueError(f"Unsupported mode: {spec.mode}")

    cmd = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        served_model,
        "--host",
        spec.host,
        "--port",
        str(spec.port),
        "--dtype",
        "bfloat16",
        "--context-length",
        str(spec.context_length),
        "--mem-fraction-static",
        str(spec.mem_fraction_static),
        "--tp",
        str(spec.tp_size),
        "--page-size",
        str(spec.page_size),
    ]
    if spec.mode == "peft_lora":
        cmd.extend([
            "--enable-lora",
            "--max-lora-rank",
            str(spec.max_lora_rank),
            "--max-loras-per-batch",
            "2",
            "--lora-paths",
            f"{spec.lora_name}={spec.peft_adapter}",
        ])

    pic_cfg = SGLangPICConfig(
        kv_store_dir=spec.kv_store_dir,
        mode="both" if spec.mode == "peft_lora" else "load",
        pin_memory=True,
        preload_ram=True,
        max_memory_gb=spec.max_memory_gb,
    )
    return cmd, pic_cfg.to_env()
