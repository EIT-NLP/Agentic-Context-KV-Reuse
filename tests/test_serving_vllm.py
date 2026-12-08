import sys
import tempfile
import types
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import torch

# Provide lightweight stub for vllm KVConnector base classes when vllm is not installed locally
if "vllm.distributed.kv_transfer.kv_connector.v1.base" not in sys.modules:
    for mod_name in (
        "vllm",
        "vllm.distributed",
        "vllm.distributed.kv_transfer",
        "vllm.distributed.kv_transfer.kv_connector",
        "vllm.distributed.kv_transfer.kv_connector.v1",
        "vllm.distributed.kv_transfer.kv_connector.v1.base",
    ):
        if mod_name not in sys.modules:
            sys.modules[mod_name] = types.ModuleType(mod_name)

    base_mod = sys.modules["vllm.distributed.kv_transfer.kv_connector.v1.base"]

    class _StubMeta:
        pass

    class _StubRole:
        WORKER = "worker"
        SCHEDULER = "scheduler"

    class _StubConnectorBase:
        def __init__(self, vllm_config=None, role=None, kv_cache_config=None):
            self._vllm_config = vllm_config
            self._role = role
            self._meta = None

        def bind_connector_metadata(self, meta):
            self._meta = meta

        def _get_connector_metadata(self):
            return self._meta

    base_mod.KVConnectorBase_V1 = _StubConnectorBase  # type: ignore[attr-defined]
    base_mod.KVConnectorMetadata = _StubMeta  # type: ignore[attr-defined]
    base_mod.KVConnectorRole = _StubRole  # type: ignore[attr-defined]

from attuner.serving.kv_store import ArtifactKVStore, CachedSpan, content_hash
from attuner.serving.vllm_pic_connector import AttunerPICConnector


class _FakeBlocks:
    def __init__(self, block_ids: list[int]):
        self._ids = list(block_ids)

    def get_block_ids(self):
        return (list(self._ids),)


def _make_vllm_config(store_dir: str, mode: str, block_size: int = 16, tp_size: int = 1):
    return SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_connector_extra_config={
                "attuner_kv_store_dir": store_dir,
                "attuner_pic_mode": mode,
                "attuner_pin_memory": False,
                "attuner_preload_ram": False,
            }
        ),
        cache_config=SimpleNamespace(block_size=block_size),
        parallel_config=SimpleNamespace(tensor_parallel_size=tp_size),
    )


class VLLMPICConnectorLifecycleTests(unittest.TestCase):
    def test_tp_gt_1_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(NotImplementedError):
                AttunerPICConnector(_make_vllm_config(tmp, "load", tp_size=2), role="scheduler")

    def test_chunked_prefill_preemption_resume_and_cancel(self):
        """Chunked prefill -> preemption -> block swap -> completion saves once from fresh blocks only."""
        with tempfile.TemporaryDirectory() as tmp:
            block_size = 16
            num_layers, kv_heads, head_dim = 2, 2, 4
            conn = AttunerPICConnector(_make_vllm_config(tmp, "save", block_size=block_size), role="worker")

            # Build vLLM 4D b_h_n_2d caches: sentinel poison in old blocks [0, 1], real data in fresh blocks [5, 6]
            caches = {
                f"model.layers.{l}.self_attn.attn": torch.zeros(
                    8, kv_heads, block_size, 2 * head_dim, dtype=torch.bfloat16
                )
                for l in range(num_layers)
            }
            for c in caches.values():
                c[0].fill_(-99.0)
                c[1].fill_(-99.0)
            torch.manual_seed(7)
            expected_kv = torch.randn(num_layers, 2, 30, kv_heads, head_dim, dtype=torch.bfloat16)
            for l in range(num_layers):
                c = caches[f"model.layers.{l}.self_attn.attn"]
                for p in range(30):
                    blk = 5 if p < 16 else 6
                    off = p % 16
                    c[blk, :, off, :head_dim] = expected_kv[l, 0, p]
                    c[blk, :, off, head_dim:] = expected_kv[l, 1, p]
            conn.register_kv_caches(caches)

            tokens = list(range(100, 130))  # 30 tokens -> fits in 2 blocks (32 slots)
            key = content_hash(tokens, namespace="artifact_base")
            req = SimpleNamespace(
                request_id="req-chunked",
                prompt_token_ids=tokens,
                num_computed_tokens=0,
                sampling_params=SimpleNamespace(extra_args=None),
                lora_request=None,
            )

            # Step 1: vLLM allocates 2 blocks [0, 1] (32 slots >= 30) but schedules only 20 tokens (chunked prefill!)
            conn.update_state_after_alloc(req, _FakeBlocks([0, 1]), num_external_tokens=0)
            sched_step1 = SimpleNamespace(
                scheduled_new_reqs=[SimpleNamespace(req_id="req-chunked", block_ids=([0, 1],), num_computed_tokens=0)],
                scheduled_cached_reqs=None,
                num_scheduled_tokens={"req-chunked": 20},
            )
            meta1 = conn.build_connector_meta(sched_step1)
            self.assertEqual(len(meta1.saves), 0, "Partial chunked prefill must NEVER emit a save!")
            conn.bind_connector_metadata(meta1)
            conn.wait_for_save()
            self.assertFalse(conn.store.has(key))

            # Step 2: Request is preempted, blocks [0, 1] freed, then resumed on fresh blocks [5, 6]
            sched_step2 = SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=["req-chunked"],
                    resumed_from_preemption=[True],
                    new_block_ids=[([5, 6],)],
                    num_computed_tokens=[0],
                ),
                num_scheduled_tokens={"req-chunked": 16},
            )
            meta2 = conn.build_connector_meta(sched_step2)
            self.assertEqual(len(meta2.saves), 0, "Resumed chunk 16/30 must still not save!")

            # Step 3: Remaining 14 tokens finish -> now 16 + 14 == 30 -> emit save ONCE using [5, 6]
            sched_step3 = SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=["req-chunked"],
                    resumed_from_preemption=[False],
                    new_block_ids=[None],
                    num_computed_tokens=[16],
                ),
                num_scheduled_tokens={"req-chunked": 14},
            )
            meta3 = conn.build_connector_meta(sched_step3)
            self.assertEqual(len(meta3.saves), 1)
            self.assertEqual(meta3.saves[0].block_ids, [5, 6])
            conn.bind_connector_metadata(meta3)
            conn.wait_for_save()
            self.assertTrue(conn.store.has(key))
            self.assertTrue(torch.equal(conn.store.get(key), expected_kv))

            # Step 4: Decode step must NOT save a second time
            sched_step4 = SimpleNamespace(
                scheduled_new_reqs=[],
                scheduled_cached_reqs=SimpleNamespace(
                    req_ids=["req-chunked"],
                    resumed_from_preemption=[False],
                    new_block_ids=[None],
                    num_computed_tokens=[30],
                ),
                num_scheduled_tokens={"req-chunked": 1},
            )
            meta4 = conn.build_connector_meta(sched_step4)
            self.assertEqual(len(meta4.saves), 0)

            conn.request_finished(req, [5, 6])
            self.assertNotIn("req-chunked", conn._req_save_keys)
            self.assertNotIn("req-chunked", conn._req_save_blocks)
            self.assertNotIn("req-chunked", conn._req_saved)

            # Cancelled mid-prefill request must leave no saved KV and no leaked state
            tokens_cancel = list(range(200, 230))
            key_cancel = content_hash(tokens_cancel, namespace="artifact_base")
            req_cancel = SimpleNamespace(
                request_id="req-cancel",
                prompt_token_ids=tokens_cancel,
                num_computed_tokens=0,
                sampling_params=SimpleNamespace(extra_args=None),
                lora_request=None,
            )
            conn.update_state_after_alloc(req_cancel, _FakeBlocks([2, 3]), num_external_tokens=0)
            conn.build_connector_meta(
                SimpleNamespace(
                    scheduled_new_reqs=[SimpleNamespace(req_id="req-cancel", block_ids=([2, 3],), num_computed_tokens=0)],
                    scheduled_cached_reqs=None,
                    num_scheduled_tokens={"req-cancel": 10},
                )
            )
            conn.request_finished(req_cancel, [2, 3])
            self.assertFalse(conn.store.has(key_cancel))
            self.assertNotIn("req-cancel", conn._req_save_keys)

    def test_external_tokens_truncation_and_both_mode_lora_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            block_size = 16
            conn = AttunerPICConnector(_make_vllm_config(tmp, "both", block_size=block_size), role="scheduler")
            kv = torch.randn(2, 2, 48, 2, 4, dtype=torch.bfloat16)
            toks = list(range(50))
            k = content_hash(toks[:48], "artifact_base")
            conn.store.put(k, kv, persist=True)
            conn.store.register_layout(
                toks,
                [CachedSpan(0, 48, k, "artifact_base", "artifact")],
                prefix_end=48,
            )

            req_load = SimpleNamespace(
                request_id="req-trunc",
                prompt_token_ids=toks,
                sampling_params=SimpleNamespace(extra_args=None),
                lora_request=None,
            )
            matched, _ = conn.get_num_new_matched_tokens(req_load, num_computed_tokens=16)
            self.assertEqual(matched, 32)
            # Scheduler only approves 16 external tokens -> load must truncate to 16 + 16 = 32
            conn.update_state_after_alloc(req_load, _FakeBlocks([0, 1]), num_external_tokens=16)
            meta = conn.build_connector_meta(
                SimpleNamespace(
                    scheduled_new_reqs=[SimpleNamespace(req_id="req-trunc")],
                    scheduled_cached_reqs=None,
                    num_scheduled_tokens={"req-trunc": 1},
                )
            )
            self.assertEqual(len(meta.loads), 1)
            self.assertEqual(meta.loads[0].start_token, 16)
            self.assertEqual(meta.loads[0].num_tokens, 32)

            # In mode="both", a LoRA request must never save into artifact_base
            req_lora = SimpleNamespace(
                request_id="req-lora",
                prompt_token_ids=list(range(300, 320)),
                num_computed_tokens=0,
                sampling_params=SimpleNamespace(extra_args={"attuner_save_chunk": True}),
                lora_request=SimpleNamespace(lora_name="attuner"),
            )
            conn.update_state_after_alloc(req_lora, _FakeBlocks([0, 1]), num_external_tokens=0)
            self.assertNotIn("req-lora", conn._req_save_keys)


if __name__ == "__main__":
    unittest.main()
