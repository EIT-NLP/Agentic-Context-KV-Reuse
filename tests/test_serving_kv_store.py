import json
import tempfile
import unittest
from pathlib import Path

import torch

from attuner.serving.kv_store import (
    ArtifactKVStore,
    CachedSpan,
    content_hash,
    gather_kv_from_sglang_pool,
    gather_kv_from_vllm_blocks,
    scatter_kv_to_sglang_pool,
    scatter_kv_to_vllm_blocks,
    scatter_layout_to_sglang_pool,
    scatter_layout_to_vllm_blocks,
)
from attuner.serving.lmcache_bridge import (
    LMCacheDeploymentSpec,
    build_lmcache_mp_kv_transfer_config,
    build_lmcache_server_command,
    build_vllm_serve_command,
)


class ServingKVStoreTests(unittest.TestCase):
    def test_store_layout_and_paged_attention_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = ArtifactKVStore(Path(tmp), pin_memory=False)
            num_layers, kv_heads, head_dim = 4, 2, 8
            block_size = 4

            pre_toks = [1, 2, 3]
            doc0_toks = [10, 11, 12, 13, 14]
            doc1_toks = [20, 21, 22, 23]
            prompt = pre_toks + doc0_toks + doc1_toks + [99, 100]

            k_pre = content_hash(pre_toks, "preamble_attuner")
            k_d0 = content_hash(doc0_toks, "artifact_base")
            k_d1 = content_hash(doc1_toks, "artifact_base")

            kv_pre = torch.randn(num_layers, 2, len(pre_toks), kv_heads, head_dim, dtype=torch.bfloat16)
            kv_d0 = torch.randn(num_layers, 2, len(doc0_toks), kv_heads, head_dim, dtype=torch.bfloat16)
            kv_d1 = torch.randn(num_layers, 2, len(doc1_toks), kv_heads, head_dim, dtype=torch.bfloat16)

            store.put(k_pre, kv_pre)
            store.put(k_d0, kv_d0)
            store.put(k_d1, kv_d1)

            spans = [
                CachedSpan(0, 3, k_pre, "preamble_attuner", "preamble"),
                CachedSpan(3, 8, k_d0, "artifact_base", "artifact"),
                CachedSpan(8, 12, k_d1, "artifact_base", "artifact"),
            ]
            store.register_layout(prompt, spans, prefix_end=12)

            # Reload from a fresh store instance (simulates cross-process worker)
            store2 = ArtifactKVStore(Path(tmp), pin_memory=False)
            layout = store2.lookup_layout(prompt)
            self.assertIsNotNone(layout)
            assembled = store2.assemble_prefix_kv(layout)
            expected = torch.cat([kv_pre, kv_d0, kv_d1], dim=2)
            self.assertTrue(torch.equal(assembled, expected))

            # Round-trip scatter/gather for ALL vLLM KV layouts: kv_first, block_first, and vLLM >=0.34 b_h_n_2d
            block_ids = [5, 2, 7]  # non-contiguous physical PagedAttention block IDs
            for layout_kind in ("kv_first", "block_first", "b_h_n_2d"):
                if layout_kind == "kv_first":
                    caches = [
                        torch.zeros(2, 10, block_size, kv_heads, head_dim, dtype=torch.bfloat16)
                        for _ in range(num_layers)
                    ]
                elif layout_kind == "block_first":
                    caches = [
                        torch.zeros(10, 2, block_size, kv_heads, head_dim, dtype=torch.bfloat16)
                        for _ in range(num_layers)
                    ]
                else:
                    caches = [
                        torch.zeros(10, kv_heads, block_size, 2 * head_dim, dtype=torch.bfloat16)
                        for _ in range(num_layers)
                    ]
                scatter_kv_to_vllm_blocks(assembled, caches, block_ids, block_size, 12)
                recovered = gather_kv_from_vllm_blocks(caches, block_ids, block_size, 12)
                self.assertTrue(torch.equal(recovered, expected), f"Roundtrip failed for {layout_kind}")

            # Verify zero-cat scatter_layout_to_vllm_blocks on b_h_n_2d
            caches_4d = [
                torch.zeros(10, kv_heads, block_size, 2 * head_dim, dtype=torch.bfloat16)
                for _ in range(num_layers)
            ]
            scatter_layout_to_vllm_blocks(store2, layout, caches_4d, block_ids, block_size, 12)
            recovered_4d = gather_kv_from_vllm_blocks(caches_4d, block_ids, block_size, 12)
            self.assertTrue(torch.equal(recovered_4d, expected))

            # Round-trip scatter/gather for SGLang MHATokenToKVPool (both 3D and 4D paged layouts)
            store_sg = ArtifactKVStore(Path(tmp), pin_memory=False, pack_mode="split")
            layout_sg = store_sg.lookup_layout(prompt)
            self.assertIsNotNone(layout_sg)
            kv_indices = torch.tensor([17, 3, 29, 0, 12, 13, 14, 15, 4, 5, 6, 7], dtype=torch.long)
            for buf_kind in ("3d", "4d_paged"):
                if buf_kind == "3d":
                    k_bufs = [torch.zeros(40, kv_heads, head_dim, dtype=torch.bfloat16) for _ in range(num_layers)]
                    v_bufs = [torch.zeros(40, kv_heads, head_dim, dtype=torch.bfloat16) for _ in range(num_layers)]
                else:
                    k_bufs = [torch.zeros(10, 4, kv_heads, head_dim, dtype=torch.bfloat16) for _ in range(num_layers)]
                    v_bufs = [torch.zeros(10, 4, kv_heads, head_dim, dtype=torch.bfloat16) for _ in range(num_layers)]
                scatter_layout_to_sglang_pool(store_sg, layout_sg, k_bufs, v_bufs, kv_indices, 12)
                recovered_sg = gather_kv_from_sglang_pool(k_bufs, v_bufs, kv_indices, 12)
                self.assertTrue(torch.equal(recovered_sg, expected), f"SGLang roundtrip failed for {buf_kind}")

            # Direct cross-engine parity: vLLM gather -> SGLang scatter -> SGLang gather
            k_cross = [torch.zeros(40, kv_heads, head_dim, dtype=torch.bfloat16) for _ in range(num_layers)]
            v_cross = [torch.zeros(40, kv_heads, head_dim, dtype=torch.bfloat16) for _ in range(num_layers)]
            scatter_kv_to_sglang_pool(recovered_4d, k_cross, v_cross, kv_indices, 12)
            self.assertTrue(torch.equal(gather_kv_from_sglang_pool(k_cross, v_cross, kv_indices, 12), expected))

    def test_lmcache_bridge_commands(self):
        spec_merged = LMCacheDeploymentSpec(
            base_model="/models/Qwen3-4B",
            merged_model="/models/Qwen3-4B-Attuner-Merged",
            mode="merged",
            kv_backend="attuner_pic",
        )
        cmd_m = build_vllm_serve_command(spec_merged)
        self.assertIn("/models/Qwen3-4B-Attuner-Merged", cmd_m)
        self.assertNotIn("--enable-lora", cmd_m)
        kv_cfg = build_lmcache_mp_kv_transfer_config(spec_merged)
        self.assertEqual(kv_cfg["kv_connector"], "AttunerPICConnector")

        spec_lora = LMCacheDeploymentSpec(
            base_model="/models/Qwen3-4B",
            peft_adapter="/models/Qwen3-4B-Attuner-PEFT",
            mode="peft_lora",
            kv_backend="lmcache_mp",
            chunk_size=64,
        )
        cmd_l = build_vllm_serve_command(spec_lora)
        self.assertIn("--enable-lora", cmd_l)
        self.assertIn("attuner=/models/Qwen3-4B-Attuner-PEFT", cmd_l)
        srv_cmd = build_lmcache_server_command(spec_lora)
        self.assertIn("blend", srv_cmd)

    def test_triton_scatter_kernels_parity_and_ram_budget(self):
        from attuner.serving.kv_store import scatter_batch_layouts_to_vllm_blocks
        from attuner.serving.triton_kv_kernels import HAS_TRITON, SGLangScatterPlan, VLLMScatterPlan

        # 1. Verify packed mode avoids RAM duplication and respects LRU max_memory_bytes
        with tempfile.TemporaryDirectory() as tmp:
            store = ArtifactKVStore(Path(tmp), pin_memory=False, pack_mode="packed", max_memory_bytes=20000)
            k1 = content_hash([1, 2, 3, 4], "artifact_base")
            k2 = content_hash([5, 6, 7, 8], "artifact_base")
            kv1 = torch.randn(4, 2, 4, 2, 8, dtype=torch.bfloat16)
            kv2 = torch.randn(4, 2, 4, 2, 8, dtype=torch.bfloat16)
            store.put(k1, kv1, persist=True)
            store.put(k2, kv2, persist=True)
            # In pack_mode="packed", raw _entries stays empty (50% RAM savings!)
            self.assertEqual(len(store._entries), 0)
            self.assertEqual(len(store._packed_entries), 2)
            self.assertTrue(torch.equal(store.get(k1), kv1))

            if torch.cuda.is_available() and HAS_TRITON:
                num_layers, kv_heads, head_dim, block_size = 8, 4, 64, 16
                kv_a = torch.randn(num_layers, 2, 20, kv_heads, head_dim, dtype=torch.bfloat16)
                kv_b = torch.randn(num_layers, 2, 12, kv_heads, head_dim, dtype=torch.bfloat16)
                ka, kb = content_hash(list(range(20)), "artifact_base"), content_hash(list(range(20, 32)), "artifact_base")
                s_gpu = ArtifactKVStore(Path(tmp) / "gpu", pin_memory=True, pack_mode="packed")
                s_gpu.put(ka, kv_a, persist=True)
                s_gpu.put(kb, kv_b, persist=True)
                prompt = list(range(34))
                layout = s_gpu.register_layout(
                    prompt,
                    [CachedSpan(0, 20, ka, "artifact_base", "artifact"), CachedSpan(20, 32, kb, "artifact_base", "artifact")],
                    prefix_end=32,
                )

                # vLLM Triton vs PyTorch exact bitwise parity (including start_token=16 L1 prefix skip!)
                caches_tri = [torch.zeros(6, kv_heads, block_size, 2 * head_dim, dtype=torch.bfloat16, device="cuda") for _ in range(num_layers)]
                caches_ref = [torch.zeros_like(c) for c in caches_tri]
                plan_v = VLLMScatterPlan(caches_tri)
                self.assertTrue(plan_v.can_use_triton)
                b_ids = [4, 1]
                scatter_batch_layouts_to_vllm_blocks(s_gpu, [(layout, b_ids, 0, 32)], caches_tri, block_size, scatter_plan=plan_v)
                scatter_layout_to_vllm_blocks(s_gpu, layout, caches_ref, b_ids, block_size, 32, scatter_plan=None)
                torch.cuda.synchronize()
                for c_t, c_r in zip(caches_tri, caches_ref):
                    self.assertTrue(torch.equal(c_t, c_r), "vLLM Triton scatter != PyTorch reference!")

                # Verify start_token=16 skips first block cleanly AND batched multi-req works
                caches_part = [torch.zeros_like(c) for c in caches_tri]
                plan_part = VLLMScatterPlan(caches_part)
                scatter_batch_layouts_to_vllm_blocks(
                    s_gpu,
                    [(layout, [4, 1], 16, 32), (layout, [5, 2], 0, 32)],
                    caches_part,
                    block_size,
                    scatter_plan=plan_part,
                )
                torch.cuda.synchronize()
                for c_p, c_r in zip(caches_part, caches_ref):
                    self.assertTrue(torch.equal(c_p[4], torch.zeros_like(c_p[4])))
                    self.assertTrue(torch.equal(c_p[1], c_r[1]))
                    self.assertTrue(torch.equal(c_p[5], c_r[4]))
                    self.assertTrue(torch.equal(c_p[2], c_r[1]))

                # SGLang Triton vs PyTorch exact bitwise parity (including start_token=16 skip)
                s_sg = ArtifactKVStore(Path(tmp) / "gpu", pin_memory=True, pack_mode="split")
                k_tri = [torch.zeros(64, kv_heads, head_dim, dtype=torch.bfloat16, device="cuda") for _ in range(num_layers)]
                v_tri = [torch.zeros(64, kv_heads, head_dim, dtype=torch.bfloat16, device="cuda") for _ in range(num_layers)]
                k_ref = [torch.zeros_like(t) for t in k_tri]
                v_ref = [torch.zeros_like(t) for t in v_tri]
                plan_s = SGLangScatterPlan(k_tri, v_tri)
                self.assertTrue(plan_s.can_use_triton)
                idx = torch.randperm(64, dtype=torch.long, device="cuda")[:32]
                scatter_layout_to_sglang_pool(s_sg, layout, k_tri, v_tri, idx, 32, scatter_plan=plan_s)
                scatter_layout_to_sglang_pool(s_sg, layout, k_ref, v_ref, idx, 32, scatter_plan=None)
                torch.cuda.synchronize()
                for a, b in zip(k_tri + v_tri, k_ref + v_ref):
                    self.assertTrue(torch.equal(a, b), "SGLang Triton scatter != PyTorch reference!")

                k_part = [torch.zeros_like(t) for t in k_tri]
                v_part = [torch.zeros_like(t) for t in v_tri]
                plan_sp = SGLangScatterPlan(k_part, v_part)
                scatter_layout_to_sglang_pool(s_sg, layout, k_part, v_part, idx, 32, start_token=20, scatter_plan=plan_sp)
                torch.cuda.synchronize()
                for kp, kr, vp, vr in zip(k_part, k_ref, v_part, v_ref):
                    self.assertTrue(torch.equal(kp[idx[:20]], torch.zeros_like(kp[idx[:20]])))
                    self.assertTrue(torch.equal(kp[idx[20:]], kr[idx[20:]]))
                    self.assertTrue(torch.equal(vp[idx[:20]], torch.zeros_like(vp[idx[:20]])))
                    self.assertTrue(torch.equal(vp[idx[20:]], vr[idx[20:]]))

    def test_prefix_sentinels_mid_span_plan_invalidation_and_store_meta(self):
        """Verify prefix [0, start_token) is never overwritten across all layouts + meta & plan checks."""
        from attuner.serving.triton_kv_kernels import SGLangScatterPlan, VLLMScatterPlan

        with tempfile.TemporaryDirectory() as tmp:
            # Non-power-of-2 H_kv=3, D=6 to exercise non-pow2 shapes
            num_layers, kv_heads, head_dim, block_size = 3, 3, 6, 4
            store = ArtifactKVStore(Path(tmp), pin_memory=False, pack_mode="both")
            kv0 = torch.randn(num_layers, 2, 10, kv_heads, head_dim, dtype=torch.bfloat16)
            kv1 = torch.randn(num_layers, 2, 6, kv_heads, head_dim, dtype=torch.bfloat16)
            k0 = content_hash(list(range(10)), "artifact_base")
            k1 = content_hash(list(range(10, 16)), "artifact_base")
            store.put(k0, kv0, persist=True)
            store.put(k1, kv1, persist=True)
            expected = torch.cat([kv0, kv1], dim=2)
            layout = store.register_layout(
                list(range(18)),
                [CachedSpan(0, 10, k0, "artifact_base", "artifact"), CachedSpan(10, 16, k1, "artifact_base", "artifact")],
                prefix_end=16,
            )

            # 1. Mid-span start_token=6 (falls inside span 0 [0, 10)): sentinel=42.0 must stay untouched!
            start_token = 6
            block_ids = [5, 2, 7, 1]
            for layout_kind in ("b_h_n_2d", "kv_first", "block_first"):
                if layout_kind == "kv_first":
                    caches = [torch.full((2, 10, block_size, kv_heads, head_dim), 42.0, dtype=torch.bfloat16) for _ in range(num_layers)]
                elif layout_kind == "block_first":
                    caches = [torch.full((10, 2, block_size, kv_heads, head_dim), 42.0, dtype=torch.bfloat16) for _ in range(num_layers)]
                else:
                    caches = [torch.full((10, kv_heads, block_size, 2 * head_dim), 42.0, dtype=torch.bfloat16) for _ in range(num_layers)]
                scatter_layout_to_vllm_blocks(store, layout, caches, block_ids, block_size, 16, start_token=start_token)
                rec = gather_kv_from_vllm_blocks(caches, block_ids, block_size, 16)
                self.assertTrue(
                    torch.equal(rec[:, :, :start_token], torch.full_like(rec[:, :, :start_token], 42.0)),
                    f"Prefix sentinel overwritten for vLLM {layout_kind}",
                )
                self.assertTrue(
                    torch.equal(rec[:, :, start_token:], expected[:, :, start_token:]),
                    f"Suffix mismatch for vLLM {layout_kind}",
                )

            # 2. SGLang mid-span start_token=6 with sentinel=42.0 on shared prefix slots & non-contiguous index view
            kv_indices = torch.arange(32, dtype=torch.long)[::2]  # stride=2 (non-contiguous!)
            self.assertFalse(kv_indices.is_contiguous())
            k_bufs = [torch.full((40, kv_heads, head_dim), 42.0, dtype=torch.bfloat16) for _ in range(num_layers)]
            v_bufs = [torch.full((40, kv_heads, head_dim), 42.0, dtype=torch.bfloat16) for _ in range(num_layers)]
            scatter_layout_to_sglang_pool(store, layout, k_bufs, v_bufs, kv_indices, 16, start_token=start_token)
            rec_sg = gather_kv_from_sglang_pool(k_bufs, v_bufs, kv_indices, 16)
            self.assertTrue(torch.equal(rec_sg[:, :, :start_token], torch.full_like(rec_sg[:, :, :start_token], 42.0)))
            self.assertTrue(torch.equal(rec_sg[:, :, start_token:], expected[:, :, start_token:]))

            # 2b. CUDA Triton non-pow2 (H=3, D=6), non-contiguous indices, mid-span sentinel, and short-index guard
            if torch.cuda.is_available():
                from attuner.serving.triton_kv_kernels import HAS_TRITON

                if HAS_TRITON:
                    caches_cu = [
                        torch.full((10, kv_heads, block_size, 2 * head_dim), 42.0, dtype=torch.bfloat16, device="cuda")
                        for _ in range(num_layers)
                    ]
                    plan_cu = VLLMScatterPlan(caches_cu)
                    self.assertTrue(plan_cu.can_use_triton)
                    scatter_layout_to_vllm_blocks(
                        store, layout, caches_cu, block_ids, block_size, 16, start_token=start_token, scatter_plan=plan_cu
                    )
                    torch.cuda.synchronize()
                    rec_cu = gather_kv_from_vllm_blocks(caches_cu, block_ids, block_size, 16)
                    self.assertTrue(torch.equal(rec_cu[:, :, :start_token], torch.full_like(rec_cu[:, :, :start_token], 42.0)))
                    self.assertTrue(torch.equal(rec_cu[:, :, start_token:], expected[:, :, start_token:]))
                    # Short or non-integer index tensor must raise ValueError before launching Triton
                    with self.assertRaises(ValueError):
                        plan_cu.scatter(
                            torch.zeros(4, num_layers, kv_heads, 2 * head_dim, dtype=torch.bfloat16, device="cuda"),
                            torch.zeros(2, dtype=torch.long, device="cuda"),
                            torch.zeros(2, dtype=torch.long, device="cuda"),
                            token_first=True,
                        )
                    with self.assertRaises(ValueError):
                        plan_cu.scatter(
                            torch.zeros(4, num_layers, kv_heads, 2 * head_dim, dtype=torch.bfloat16, device="cuda"),
                            torch.zeros(4, dtype=torch.float32, device="cuda"),
                            torch.zeros(4, dtype=torch.long, device="cuda"),
                            token_first=True,
                        )
                    # Replacing layer 1 invalidates plan
                    self.assertFalse(plan_cu.matches([caches_cu[0], torch.zeros_like(caches_cu[1]), caches_cu[2]]))

                    # SGLang CUDA Triton with non-contiguous kv_indices[::2] + mid-span sentinel
                    k_cu = [torch.full((40, kv_heads, head_dim), 42.0, dtype=torch.bfloat16, device="cuda") for _ in range(num_layers)]
                    v_cu = [torch.full((40, kv_heads, head_dim), 42.0, dtype=torch.bfloat16, device="cuda") for _ in range(num_layers)]
                    plan_scu = SGLangScatterPlan(k_cu, v_cu)
                    self.assertTrue(plan_scu.can_use_triton)
                    idx_cu = torch.arange(32, dtype=torch.long, device="cuda")[::2]
                    scatter_layout_to_sglang_pool(
                        store, layout, k_cu, v_cu, idx_cu, 16, start_token=start_token, scatter_plan=plan_scu
                    )
                    torch.cuda.synchronize()
                    rec_scu = gather_kv_from_sglang_pool(k_cu, v_cu, idx_cu, 16)
                    self.assertTrue(torch.equal(rec_scu[:, :, :start_token], torch.full_like(rec_scu[:, :, :start_token], 42.0)))
                    self.assertTrue(torch.equal(rec_scu[:, :, start_token:], expected[:, :, start_token:]))
                    self.assertFalse(plan_scu.matches([k_cu[0], torch.zeros_like(k_cu[1]), k_cu[2]], v_cu))

            # 3. Replacing a non-zero layer buffer invalidates ScatterPlan signature
            caches_v = [torch.zeros(4, kv_heads, block_size, 2 * head_dim, dtype=torch.bfloat16) for _ in range(num_layers)]
            plan_v = VLLMScatterPlan(caches_v)
            caches_v_swapped = [caches_v[0], torch.zeros_like(caches_v[1]), caches_v[2]]
            self.assertNotEqual(
                plan_v._layer_sig[1][0],
                int(caches_v_swapped[1].data_ptr()),
            )
            self.assertFalse(plan_v.matches(caches_v_swapped))

            plan_s = SGLangScatterPlan(k_bufs, v_bufs)
            k_swapped = [k_bufs[0], torch.zeros_like(k_bufs[1]), k_bufs[2]]
            self.assertFalse(plan_s.matches(k_swapped, v_bufs))

            # 4. Store metadata validation catches incompatible model geometry
            store.validate_or_write_meta(num_layers=3, num_kv_heads=3, head_dim=6, dtype="bfloat16", tp_size=1)
            with self.assertRaises(ValueError):
                store.validate_or_write_meta(num_layers=4, num_kv_heads=3, head_dim=6, dtype="bfloat16", tp_size=1)

            # 5. Oversized single entry with disk backing stays on disk and never blows RAM cap
            tiny_store = ArtifactKVStore(Path(tmp) / "tiny", pin_memory=False, pack_mode="packed", max_memory_bytes=64)
            tiny_store.put(k0, kv0, persist=True)
            self.assertEqual(tiny_store.stats["total_bytes"], 0)
            self.assertTrue(torch.equal(tiny_store.get(k0), kv0))


if __name__ == "__main__":
    unittest.main()
