"""Native vLLM V1 KVConnector for zero-recompute PIC + Attuner serving.

Plugs directly into vLLM V1's ``KVConnectorBase_V1`` lifecycle so vLLM runs
native FlashAttention / FlashInfer + PagedAttention + CUDA Graphs while
injecting independently pre-computed base-model artifact KV caches into GPU
blocks with **0% artifact recomputation**.

Supports both serving architectures seamlessly:
- **Merged HF weights**: Offline pre-compute uses unmodified base ``Qwen3-4B``;
  online vLLM worker serves ``Qwen3-4B-Attuner-Merged`` with 0% LoRA overhead.
- **Single-Engine PEFT LoRA**: One vLLM engine with ``--enable-lora`` builds
  cold artifact KV caches with LoRA disabled (``lora_request=None``) and serves
  online PIC+Attuner requests with ``LoRARequest("attuner", ...)``.
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorBase_V1,
    KVConnectorMetadata,
    KVConnectorRole,
)

from .kv_store import (
    ArtifactKVStore,
    PromptPICLayout,
    _detect_kv_layout,
    content_hash,
    gather_kv_from_vllm_blocks,
    scatter_batch_layouts_to_vllm_blocks,
    scatter_kv_to_vllm_blocks,
    scatter_layout_to_vllm_blocks,
)
from .triton_kv_kernels import VLLMScatterPlan

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.request import Request


def _layer_sort_key(layer_name: str) -> tuple[int, str]:
    m = re.search(r"\.layers\.(\d+)\.", layer_name)
    return (int(m.group(1)) if m else 10**9, layer_name)


@dataclass
class _LoadReqMeta:
    req_id: str
    prompt_hash: str
    start_token: int
    num_tokens: int
    block_ids: list[int]


@dataclass
class _SaveReqMeta:
    req_id: str
    cache_key: str
    num_tokens: int
    block_ids: list[int]


@dataclass
class AttunerPICMetadata(KVConnectorMetadata):
    loads: list[_LoadReqMeta] = field(default_factory=list)
    saves: list[_SaveReqMeta] = field(default_factory=list)


class AttunerPICConnector(KVConnectorBase_V1):
    """vLLM V1 KVConnector injecting position-independent artifact KV into PagedAttention."""

    def __init__(self, vllm_config: "VllmConfig", role: KVConnectorRole, kv_cache_config: Any = None):
        super().__init__(vllm_config=vllm_config, role=role, kv_cache_config=kv_cache_config)
        parallel_cfg = getattr(vllm_config, "parallel_config", None)
        tp_size = int(getattr(parallel_cfg, "tensor_parallel_size", 1) or 1)
        if tp_size != 1:
            raise NotImplementedError(
                f"AttunerPICConnector currently supports tensor_parallel_size=1 only (got {tp_size})"
            )
        extra = (
            vllm_config.kv_transfer_config.kv_connector_extra_config
            if vllm_config.kv_transfer_config is not None
            else {}
        ) or {}
        self.storage_dir = extra.get("attuner_kv_store_dir", "/tmp/attuner_pic_kv_store")
        self.mode = extra.get("attuner_pic_mode", "load")  # "load" | "save" | "both"
        self.save_namespace = extra.get("attuner_save_namespace", "artifact_base")
        self.pin_memory = bool(extra.get("attuner_pin_memory", True))
        self.preload_ram = bool(extra.get("attuner_preload_ram", True))
        max_mem_gb = extra.get("attuner_max_memory_gb")
        max_mem_bytes = int(float(max_mem_gb) * (1024 ** 3)) if max_mem_gb is not None else None
        self.block_size = int(vllm_config.cache_config.block_size)

        self.store = ArtifactKVStore(
            self.storage_dir,
            pin_memory=self.pin_memory,
            max_memory_bytes=max_mem_bytes,
        )
        self._ordered_layer_names: list[str] = []
        self._kv_caches: list[torch.Tensor] = []
        self._scatter_plan: VLLMScatterPlan | None = None

        # Scheduler-side per-request staging state
        self._pending_loads: dict[str, tuple[PromptPICLayout, int, list[int]]] = {}
        self._req_layouts: dict[str, tuple[PromptPICLayout, int]] = {}
        self._req_save_keys: dict[str, tuple[str, int]] = {}
        self._req_save_blocks: dict[str, list[int]] = {}
        self._req_save_computed: dict[str, int] = {}
        self._req_saved: set[str] = set()
        self._req_alloc_updated: set[str] = set()

    # ------------------------------------------------------------------
    # Worker-side hooks
    # ------------------------------------------------------------------
    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        self._ordered_layer_names = sorted(kv_caches.keys(), key=_layer_sort_key)
        self._kv_caches = [kv_caches[name] for name in self._ordered_layer_names]
        self._scatter_plan = VLLMScatterPlan(self._kv_caches)
        if self._kv_caches:
            first = self._kv_caches[0]
            layout_kind = _detect_kv_layout(first)
            if layout_kind == "b_h_n_2d":
                h_kv, head_dim = int(first.shape[1]), int(first.shape[3]) // 2
            else:
                h_kv, head_dim = int(first.shape[3]), int(first.shape[4])
            self.store.validate_or_write_meta(
                num_layers=len(self._kv_caches),
                num_kv_heads=h_kv,
                head_dim=head_dim,
                dtype=str(first.dtype).removeprefix("torch."),
                tp_size=1,
            )
        if self.preload_ram and self.mode in ("load", "both"):
            loaded = self.store.preload_all()
            if loaded == 0 and self.mode == "load":
                print(
                    f"[AttunerPICConnector] Warning: 0 KV entries preloaded from {self.storage_dir}; "
                    "populate the store and register prompt layouts before serving for PIC hits.",
                    file=sys.stderr,
                    flush=True,
                )

    def start_load_kv(self, forward_context: "ForwardContext", **kwargs: Any) -> None:
        meta = self._get_connector_metadata()
        if not isinstance(meta, AttunerPICMetadata) or not meta.loads:
            return
        if not self._kv_caches:
            raise RuntimeError("AttunerPICConnector.start_load_kv called before register_kv_caches")
        batch_items: list[tuple[PromptPICLayout, list[int], int, int]] = []
        for item in meta.loads:
            layout = self.store.lookup_layout_by_hash(item.prompt_hash)
            if layout is None:
                raise KeyError(f"PIC layout {item.prompt_hash} missing for req {item.req_id}")
            batch_items.append((layout, item.block_ids, item.start_token, item.num_tokens))
        scatter_batch_layouts_to_vllm_blocks(
            self.store,
            batch_items,
            self._kv_caches,
            self.block_size,
            scatter_plan=self._scatter_plan,
        )

    def wait_for_layer_load(self, layer_name: str) -> None:
        return None

    def save_kv_layer(
        self,
        layer_name: str,
        kv_layer: torch.Tensor,
        attn_metadata: Any,
        **kwargs: Any,
    ) -> None:
        return None

    def wait_for_save(self) -> None:
        meta = self._get_connector_metadata()
        if not isinstance(meta, AttunerPICMetadata) or not meta.saves:
            return
        if not self._kv_caches:
            return
        for item in meta.saves:
            if not self.store.has(item.cache_key):
                kv = gather_kv_from_vllm_blocks(
                    self._kv_caches,
                    item.block_ids,
                    self.block_size,
                    item.num_tokens,
                )
                self.store.put(item.cache_key, kv, persist=True)

    # ------------------------------------------------------------------
    # Scheduler-side hooks
    # ------------------------------------------------------------------
    def get_num_new_matched_tokens(
        self,
        request: "Request",
        num_computed_tokens: int,
    ) -> tuple[int, bool]:
        if self.mode not in ("load", "both"):
            return 0, False
        token_ids = list(request.prompt_token_ids)
        layout = self.store.lookup_layout(token_ids)
        if layout is None or layout.prefix_end <= num_computed_tokens:
            return 0, False
        # Verify all constituent spans exist in the store
        for span in layout.spans:
            if span.start >= layout.prefix_end:
                break
            if not self.store.has(span.key):
                return 0, False
        # vLLM requires at least 1 uncached token to run prefill for the first logit
        injectable = min(layout.prefix_end, len(token_ids) - 1)
        injectable = (injectable // self.block_size) * self.block_size
        if injectable <= num_computed_tokens:
            return 0, False
        adjusted = PromptPICLayout(
            prompt_hash=layout.prompt_hash,
            prompt_len=layout.prompt_len,
            prefix_end=injectable,
            spans=layout.spans,
        )
        self._req_layouts[request.request_id] = (adjusted, int(num_computed_tokens))
        return injectable - num_computed_tokens, False

    def update_state_after_alloc(
        self,
        request: "Request",
        blocks: "KVCacheBlocks",
        num_external_tokens: int,
    ) -> None:
        block_ids = list(blocks.get_block_ids()[0]) if hasattr(blocks, "get_block_ids") else []
        req_id = request.request_id
        if req_id in self._req_layouts:
            layout, start_tok = self._req_layouts.pop(req_id)
            if num_external_tokens > 0:
                approved_end = min(
                    layout.prefix_end,
                    start_tok + int(num_external_tokens),
                    len(block_ids) * self.block_size,
                )
                approved_end = (approved_end // self.block_size) * self.block_size
                if approved_end > start_tok:
                    if approved_end != layout.prefix_end:
                        layout = PromptPICLayout(
                            prompt_hash=layout.prompt_hash,
                            prompt_len=layout.prompt_len,
                            prefix_end=approved_end,
                            spans=layout.spans,
                        )
                    self._pending_loads[req_id] = (layout, start_tok, block_ids)
                    return
            # No external tokens approved for this allocation; clear any stale pending load
            self._pending_loads.pop(req_id, None)
        elif num_external_tokens == 0:
            self._pending_loads.pop(req_id, None)

        if self.mode in ("save", "both"):
            token_ids = list(request.prompt_token_ids)
            ns = self.save_namespace
            extra_args = getattr(request, "sampling_params", None)
            if extra_args is not None and getattr(extra_args, "extra_args", None):
                ns = extra_args.extra_args.get("attuner_save_namespace", ns)
                save_flag = bool(extra_args.extra_args.get("attuner_save_chunk", self.mode == "save"))
            else:
                save_flag = self.mode == "save"
            # In single-engine PEFT ("both") mode, never pollute base artifact namespaces with LoRA KV
            if save_flag and self.mode == "both" and ns == "artifact_base" and getattr(request, "lora_request", None) is not None:
                save_flag = False
            if save_flag:
                key = content_hash(token_ids, namespace=ns)
                self._req_save_keys[req_id] = (key, len(token_ids))
                self._req_save_blocks[req_id] = list(block_ids)
                self._req_save_computed[req_id] = int(getattr(request, "num_computed_tokens", 0) or 0)
                self._req_saved.discard(req_id)
                self._req_alloc_updated.add(req_id)

    def build_connector_meta(self, scheduler_output: "SchedulerOutput") -> KVConnectorMetadata:
        meta = AttunerPICMetadata()
        scheduled_ids: set[str] = set()
        for req in getattr(scheduler_output, "scheduled_new_reqs", ()):
            req_id = req.req_id
            scheduled_ids.add(req_id)
            if req_id in self._req_save_keys:
                req_blocks = getattr(req, "block_ids", None)
                if req_blocks:
                    flat_blocks = list(req_blocks[0]) if isinstance(req_blocks[0], (list, tuple)) else list(req_blocks)
                    self._req_save_blocks[req_id] = flat_blocks
                req_comp = getattr(req, "num_computed_tokens", None)
                if req_comp is not None:
                    self._req_save_computed[req_id] = int(req_comp)

        cached_reqs = getattr(scheduler_output, "scheduled_cached_reqs", None)
        if cached_reqs is not None:
            if hasattr(cached_reqs, "req_ids"):
                req_ids = list(cached_reqs.req_ids)
                new_block_ids_list = getattr(cached_reqs, "new_block_ids", None) or ()
                resumed_flags = getattr(cached_reqs, "resumed_from_preemption", None)
                resumed_ids = set(getattr(cached_reqs, "resumed_req_ids", None) or ())
                cached_computed = getattr(cached_reqs, "num_computed_tokens", None)
                for idx, req_id in enumerate(req_ids):
                    scheduled_ids.add(req_id)
                    is_resumed = (req_id in resumed_ids) or (
                        resumed_flags is not None and idx < len(resumed_flags) and bool(resumed_flags[idx])
                    )
                    new_b = new_block_ids_list[idx] if idx < len(new_block_ids_list) else None
                    added = (
                        list(new_b[0]) if isinstance(new_b[0], (list, tuple)) else list(new_b)
                    ) if new_b else []
                    if req_id in self._req_save_keys:
                        if is_resumed:
                            # Preempted request was allocated a fresh block table; discard freed old blocks
                            if new_b is not None:
                                self._req_save_blocks[req_id] = list(added)
                            elif req_id not in self._req_alloc_updated:
                                self._req_save_blocks[req_id] = []
                            self._req_save_computed[req_id] = (
                                int(cached_computed[idx])
                                if (cached_computed is not None and idx < len(cached_computed))
                                else 0
                            )
                        else:
                            if added:
                                self._req_save_blocks.setdefault(req_id, []).extend(added)
                            if cached_computed is not None and idx < len(cached_computed):
                                self._req_save_computed[req_id] = int(cached_computed[idx])
            else:
                for req in cached_reqs:
                    req_id = req.req_id
                    scheduled_ids.add(req_id)
                    if req_id in self._req_save_keys:
                        is_resumed = bool(getattr(req, "resumed_from_preemption", False))
                        new_b = getattr(req, "new_block_ids", None)
                        added = (
                            list(new_b[0]) if isinstance(new_b[0], (list, tuple)) else list(new_b)
                        ) if new_b else []
                        if is_resumed:
                            self._req_save_blocks[req_id] = list(added) if new_b is not None else []
                            self._req_save_computed[req_id] = int(getattr(req, "num_computed_tokens", 0) or 0)
                        else:
                            if added:
                                self._req_save_blocks.setdefault(req_id, []).extend(added)
                            req_comp = getattr(req, "num_computed_tokens", None)
                            if req_comp is not None:
                                self._req_save_computed[req_id] = int(req_comp)

        num_sched_map = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
        for req_id in list(self._pending_loads.keys()):
            if req_id in scheduled_ids:
                layout, start_tok, block_ids = self._pending_loads.pop(req_id)
                meta.loads.append(
                    _LoadReqMeta(
                        req_id=req_id,
                        prompt_hash=layout.prompt_hash,
                        start_token=start_tok,
                        num_tokens=layout.prefix_end,
                        block_ids=block_ids,
                    )
                )

        for req_id in list(self._req_save_keys.keys()):
            if req_id not in scheduled_ids or req_id in self._req_saved:
                continue
            key, num_tokens = self._req_save_keys[req_id]
            block_ids = self._req_save_blocks.get(req_id, [])
            num_sched = int(num_sched_map.get(req_id, 0))
            prev_computed = int(self._req_save_computed.get(req_id, 0))
            after_computed = prev_computed + num_sched
            self._req_save_computed[req_id] = after_computed
            if num_sched > 0 and after_computed >= num_tokens and len(block_ids) * self.block_size >= num_tokens:
                self._req_saved.add(req_id)
                self._req_save_keys.pop(req_id, None)
                self._req_save_blocks.pop(req_id, None)
                self._req_save_computed.pop(req_id, None)
                meta.saves.append(
                    _SaveReqMeta(
                        req_id=req_id,
                        cache_key=key,
                        num_tokens=num_tokens,
                        block_ids=list(block_ids),
                    )
                )
        self._req_alloc_updated.clear()
        return meta

    def request_finished(self, request: "Request", block_ids: list[int]) -> tuple[bool, dict[str, Any] | None]:
        req_id = request.request_id
        self._req_layouts.pop(req_id, None)
        self._req_save_keys.pop(req_id, None)
        self._req_save_blocks.pop(req_id, None)
        self._req_save_computed.pop(req_id, None)
        self._req_saved.discard(req_id)
        self._req_alloc_updated.discard(req_id)
        self._pending_loads.pop(req_id, None)
        return False, None
