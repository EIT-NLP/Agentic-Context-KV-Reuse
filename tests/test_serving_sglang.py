import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path

import torch

from attuner.serving.kv_store import ArtifactKVStore, CachedSpan, content_hash
from attuner.serving.sglang_pic_adapter import (
    SGLangDeploymentSpec,
    SGLangPICConfig,
    build_sglang_serve_command,
    create_attuner_radix_cache_class,
)


@dataclass
class _FakeRadixKey:
    token_ids: list[int]
    extra_key: str | None = None

    def __getitem__(self, s):
        return _FakeRadixKey(list(self.token_ids[s]), extra_key=self.extra_key)


@dataclass
class _FakeMatchParams:
    key: _FakeRadixKey


@dataclass
class _FakeMatchResult:
    device_indices: torch.Tensor
    last_device_node: object


class _FakeKVPool:
    def __init__(self, max_slots: int, num_layers: int, kv_heads: int, head_dim: int):
        self.k_buffer = [torch.zeros(max_slots, kv_heads, head_dim, dtype=torch.bfloat16) for _ in range(num_layers)]
        self.v_buffer = [torch.zeros(max_slots, kv_heads, head_dim, dtype=torch.bfloat16) for _ in range(num_layers)]


class _FakeAllocator:
    def __init__(self, kv_pool: _FakeKVPool, max_slots: int):
        self._pool = kv_pool
        self._free = list(range(max_slots))
        self.freed_history: list[int] = []

    def get_kvcache(self):
        return self._pool

    def alloc(self, n: int):
        if len(self._free) < n:
            return None
        chosen = self._free[:n]
        self._free = self._free[n:]
        return torch.tensor(chosen, dtype=torch.long)

    def free(self, indices: torch.Tensor):
        vals = indices.tolist()
        self.freed_history.extend(vals)
        self._free.extend(vals)


class _FakeReqToTokenPool:
    def __init__(self, max_reqs: int, max_len: int):
        self.req_to_token = torch.zeros(max_reqs, max_len, dtype=torch.long)


class _FakeReq:
    def __init__(self, token_ids: list[int], req_pool_idx: int, extra_key: str | None = None):
        self.origin_input_ids = token_ids
        self.req_pool_idx = req_pool_idx
        self.extra_key = extra_key


class _FakeRadixCache:
    """Minimal in-memory mock of SGLang's RadixCache for unit testing."""

    def __init__(self, req_to_token_pool, token_to_kv_pool_allocator, page_size: int = 1):
        self.req_to_token_pool = req_to_token_pool
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        self.page_size = page_size
        self._entries: dict[tuple[tuple[int, ...], str | None], torch.Tensor] = {}

    def match_prefix(self, key):
        raw_key = key.key if hasattr(key, "key") else key
        toks = tuple(raw_key.token_ids if hasattr(raw_key, "token_ids") else raw_key)
        extra = getattr(raw_key, "extra_key", None)
        best = torch.empty(0, dtype=torch.long)
        for (k_toks, k_extra), idxs in self._entries.items():
            if k_extra != extra:
                continue
            if len(k_toks) <= len(toks) and toks[: len(k_toks)] == k_toks and len(idxs) > len(best):
                best = idxs
        return _FakeMatchResult(device_indices=best, last_device_node="node")

    def insert(self, key, value: torch.Tensor):
        toks = tuple(key.token_ids if hasattr(key, "token_ids") else key)
        extra = getattr(key, "extra_key", None)
        # Check if a shorter prefix is already stored
        overlap = 0
        for (k_toks, k_extra), idxs in self._entries.items():
            if k_extra == extra and len(k_toks) <= len(toks) and toks[: len(k_toks)] == k_toks:
                overlap = max(overlap, len(idxs))
        self._entries[(toks, extra)] = value
        return overlap

    def evict(self, num_tokens: int):
        for k in list(self._entries.keys()):
            idxs = self._entries.pop(k)
            self.token_to_kv_pool_allocator.free(idxs)
            if len(self.token_to_kv_pool_allocator._free) >= num_tokens:
                break

    def cache_finished_req(self, req):
        return None


class SGLangPICAdapterTests(unittest.TestCase):
    def test_radix_save_and_load_with_page_alignment_and_lora_extra_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            num_layers, kv_heads, head_dim = 4, 2, 8
            pool = _FakeKVPool(64, num_layers, kv_heads, head_dim)
            alloc = _FakeAllocator(pool, 64)
            r2t = _FakeReqToTokenPool(4, 32)

            PICRadix = create_attuner_radix_cache_class(_FakeRadixCache)

            # 1. Save mode: simulate SGLang writing base-model KV for preamble + 2 artifacts
            save_cfg = SGLangPICConfig(tmp, mode="save", save_namespace="artifact_base", pin_memory=False, preload_ram=False)
            cache_save = PICRadix(r2t, alloc, page_size=4, attuner_pic_config=save_cfg)

            pre_toks = [1, 2, 3, 4]
            doc0_toks = [10, 11, 12, 13]
            doc1_toks = [20, 21, 22, 23]
            kv_pre = torch.randn(num_layers, 2, 4, kv_heads, head_dim, dtype=torch.bfloat16)
            kv_d0 = torch.randn(num_layers, 2, 4, kv_heads, head_dim, dtype=torch.bfloat16)
            kv_d1 = torch.randn(num_layers, 2, 4, kv_heads, head_dim, dtype=torch.bfloat16)

            for req_idx, (toks, kv, extra_key) in enumerate([
                (pre_toks, kv_pre, "attuner_ns:preamble_attuner"),
                (doc0_toks, kv_d0, None),
                (doc1_toks, kv_d1, None),
            ]):
                slots = alloc.alloc(len(toks))
                for l in range(num_layers):
                    pool.k_buffer[l][slots] = kv[l, 0]
                    pool.v_buffer[l][slots] = kv[l, 1]
                r2t.req_to_token[req_idx, : len(toks)] = slots
                cache_save.cache_finished_req(_FakeReq(toks, req_idx, extra_key=extra_key))

            # Register PIC layout for assembled prompt: [pre, doc1, doc0, question...]
            prompt = pre_toks + doc1_toks + doc0_toks + [99, 100]
            store = ArtifactKVStore(tmp, pin_memory=False)
            spans = [
                CachedSpan(0, 4, content_hash(pre_toks, "preamble_attuner"), "preamble_attuner", "preamble"),
                CachedSpan(4, 8, content_hash(doc1_toks, "artifact_base"), "artifact_base", "artifact"),
                CachedSpan(8, 12, content_hash(doc0_toks, "artifact_base"), "artifact_base", "artifact"),
            ]
            store.register_layout(prompt, spans, prefix_end=12)

            # 2. Load mode on a fresh pool + RadixCache (with LoRA extra_key namespace!)
            pool2 = _FakeKVPool(64, num_layers, kv_heads, head_dim)
            alloc2 = _FakeAllocator(pool2, 64)
            load_cfg = SGLangPICConfig(tmp, mode="load", pin_memory=False, preload_ram=True)
            cache_load = PICRadix(r2t, alloc2, page_size=4, attuner_pic_config=load_cfg)

            match = cache_load.match_prefix(_FakeMatchParams(_FakeRadixKey(prompt, extra_key="lora_attuner")))
            self.assertEqual(len(match.device_indices), 12)
            expected = torch.cat([kv_pre, kv_d1, kv_d0], dim=2)
            for l in range(num_layers):
                self.assertTrue(torch.equal(pool2.k_buffer[l][match.device_indices], expected[l, 0]))
                self.assertTrue(torch.equal(pool2.v_buffer[l][match.device_indices], expected[l, 1]))

            # Second match hits L1 RadixCache directly without allocating new slots
            free_before = len(alloc2._free)
            match2 = cache_load.match_prefix(_FakeMatchParams(_FakeRadixKey(prompt, extra_key="lora_attuner")))
            self.assertEqual(len(match2.device_indices), 12)
            self.assertEqual(len(alloc2._free), free_before)

    def test_sglang_serve_command_builder(self):
        spec_m = SGLangDeploymentSpec(
            base_model="/models/Qwen3-4B",
            merged_model="/models/Qwen3-4B-Attuner-Merged",
            mode="merged",
        )
        cmd_m, env_m = build_sglang_serve_command(spec_m)
        self.assertIn("/models/Qwen3-4B-Attuner-Merged", cmd_m)
        self.assertNotIn("--enable-lora", cmd_m)
        self.assertEqual(env_m["ATTUNER_SGLANG_PIC_ENABLE"], "1")
        self.assertEqual(env_m["ATTUNER_SGLANG_PIC_MODE"], "load")

        spec_l = SGLangDeploymentSpec(
            base_model="/models/Qwen3-4B",
            peft_adapter="/models/Qwen3-4B-Attuner-PEFT",
            mode="peft_lora",
            max_memory_gb=24.0,
        )
        cmd_l, env_l = build_sglang_serve_command(spec_l)
        self.assertIn("--enable-lora", cmd_l)
        self.assertIn("attuner=/models/Qwen3-4B-Attuner-PEFT", cmd_l)
        self.assertEqual(env_l["ATTUNER_SGLANG_PIC_MODE"], "both")
        self.assertEqual(env_l["ATTUNER_SGLANG_MAX_MEMORY_GB"], "24.0")

        with self.assertRaises(NotImplementedError):
            build_sglang_serve_command(
                SGLangDeploymentSpec(base_model="/m", merged_model="/m2", mode="merged", tp_size=2)
            )

    def test_eviction_retry_failure_rematches_and_both_mode_save_guards(self):
        import gc
        import sys
        import types
        from types import SimpleNamespace

        from attuner.serving.sglang_pic_adapter import (
            _TREE_CACHE_STATES,
            _install_sglang_q_only_lora_fix,
            attach_attuner_pic_to_tree_cache,
        )

        with tempfile.TemporaryDirectory() as tmp:
            num_layers, kv_heads, head_dim = 2, 2, 4
            # Pool has ONLY 8 slots total -> injecting 12 tokens will trigger evict AND still fail alloc!
            pool = _FakeKVPool(8, num_layers, kv_heads, head_dim)
            alloc = _FakeAllocator(pool, 8)
            r2t = _FakeReqToTokenPool(4, 32)
            PICRadix = create_attuner_radix_cache_class(_FakeRadixCache)

            # Seed store with a 12-token prompt layout
            store = ArtifactKVStore(tmp, pin_memory=False)
            toks = list(range(14))
            k = content_hash(toks[:12], "artifact_base")
            store.put(k, torch.randn(num_layers, 2, 12, kv_heads, head_dim, dtype=torch.bfloat16), persist=True)
            store.register_layout(toks, [CachedSpan(0, 12, k, "artifact_base", "artifact")], prefix_end=12)

            cache = PICRadix(
                r2t,
                alloc,
                page_size=1,
                attuner_pic_config=SGLangPICConfig(tmp, mode="both", pin_memory=False, preload_ram=True),
            )
            # Pre-populate L1 radix with a 4-token prefix so orig_match returns len=4 before eviction wipes it
            s4 = alloc.alloc(4)
            cache.insert(_FakeRadixKey(toks[:4]), s4)
            res = cache.match_prefix(_FakeMatchParams(_FakeRadixKey(toks)))
            # After eviction + failed alloc, match_prefix MUST have re-matched and returned empty (NOT stale 4-token match!)
            self.assertEqual(len(res.device_indices), 0)

            # Partial checkpoint (up_to < len(origin_input_ids)) or aborted chunked on_release must NOT save
            class _CkptRadix(_FakeRadixCache):
                def checkpoint(self, req, up_to=None):
                    return None

                def on_release(self, req):
                    return None

            ckpt_cache = _CkptRadix(r2t, alloc, page_size=1)
            attach_attuner_pic_to_tree_cache(
                ckpt_cache, SGLangPICConfig(tmp, mode="both", pin_memory=False, preload_ram=False)
            )
            req_toks = [50, 51, 52, 53]
            slots = alloc.alloc(4)
            r2t.req_to_token[0, :4] = slots
            req_partial = _FakeReq(req_toks, 0, extra_key="attuner_save")
            ckpt_cache.checkpoint(req_partial, up_to=2)
            self.assertFalse(store.has(content_hash(req_toks, "artifact_base")))

            req_aborted_chunk = _FakeReq(req_toks, 0, extra_key="attuner_save")
            req_aborted_chunk.is_chunked = 1
            ckpt_cache.on_release(req_aborted_chunk)
            self.assertFalse(store.has(content_hash(req_toks, "artifact_base")))

            # Online LoRA request in mode="both" must NOT pollute artifact_base
            req_lora = _FakeReq(req_toks, 0, extra_key="attuner_save")
            req_lora.lora_path = "attuner"
            ckpt_cache.cache_finished_req(req_lora)
            self.assertFalse(store.has(content_hash(req_toks, "artifact_base")))

            # Unmarked online request in mode="both" must NOT save
            req_plain = _FakeReq(req_toks, 0, extra_key=None)
            ckpt_cache.cache_finished_req(req_plain)
            self.assertFalse(store.has(content_hash(req_toks, "artifact_base")))

            # Explicit base build request (lora_path=None, extra_key="attuner_save") DOES save once complete
            req_ok = _FakeReq(req_toks, 0, extra_key="attuner_save")
            ckpt_cache.cache_finished_req(req_ok)
            self.assertTrue(store.has(content_hash(req_toks, "artifact_base")))

            # Verify weakref cleanup removes state from _TREE_CACHE_STATES on GC
            cid = id(ckpt_cache)
            self.assertIn(cid, _TREE_CACHE_STATES)
            del ckpt_cache
            gc.collect()
            self.assertNotIn(cid, _TREE_CACHE_STATES)

            # Verify GQA Q-only LoRA hook reads self.base_hf_config (32 Q heads, 8 KV heads -> 1/4 V width!)
            captured: dict = {}

            class _FakeLoRAAdapter:
                def __init__(self, base_hf_config):
                    self.base_hf_config = base_hf_config
                    self.config = SimpleNamespace()  # intentionally lacks hf_config

                def normalize_qkv_proj(self, weight_names, weights):
                    captured["names"] = list(weight_names)
                    captured["weights"] = dict(weights)
                    return weight_names, weights

            fake_sgl_lora = types.ModuleType("sglang.srt.lora.lora")
            fake_sgl_lora.LoRAAdapter = _FakeLoRAAdapter  # type: ignore[attr-defined]
            saved_mods = {}
            for m in ("sglang", "sglang.srt", "sglang.srt.lora", "sglang.srt.lora.lora"):
                saved_mods[m] = sys.modules.get(m)
            try:
                for m in ("sglang", "sglang.srt", "sglang.srt.lora"):
                    sys.modules[m] = types.ModuleType(m)
                sys.modules["sglang.srt.lora.lora"] = fake_sgl_lora
                _install_sglang_q_only_lora_fix()

                adapter = _FakeLoRAAdapter(SimpleNamespace(num_attention_heads=32, num_key_value_heads=8))
                w = {
                    "layers.16.self_attn.q_proj.lora_A": torch.ones(8, 2560),
                    "layers.16.self_attn.q_proj.lora_B": torch.ones(4096, 8),
                }
                adapter.normalize_qkv_proj(list(w.keys()), dict(w))
                self.assertEqual(tuple(captured["weights"]["layers.16.self_attn.v_proj.lora_A"].shape), (8, 2560))
                self.assertEqual(tuple(captured["weights"]["layers.16.self_attn.v_proj.lora_B"].shape), (1024, 8))

                # Missing HF config must raise rather than silently falling back to 1:1
                bad_adapter = _FakeLoRAAdapter(None)
                with self.assertRaises(ValueError):
                    bad_adapter.normalize_qkv_proj(list(w.keys()), dict(w))
            finally:
                for m, prev in saved_mods.items():
                    if prev is None:
                        sys.modules.pop(m, None)
                    else:
                        sys.modules[m] = prev


if __name__ == "__main__":
    unittest.main()
