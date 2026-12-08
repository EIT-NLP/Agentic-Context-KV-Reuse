"""End-to-end vLLM + Attuner PIC benchmark & parity verification harness.

Evaluates four serving configurations on vLLM V1 (FlashAttention + PagedAttention):
1. ``vllm_full``: Full causal prefill (no KV reuse) — quality upper bound & TTFT baseline.
2. ``vllm_pic``: Base model + ``AttunerPICConnector`` (0% artifact recomputation).
3. ``vllm_pic_attuner_merged``: Base-cached artifact KV + Merged Attuner online (0% LoRA overhead).
4. ``vllm_pic_attuner_lora``: Single-engine vLLM (``enable_lora=True``) — Base builds cold
   artifact KV, ``LoRARequest("attuner")`` runs online prefill & decode.

Also runs mathematical parity checks (Merged vs PyTorch LoRA, and vLLM Merged vs vLLM PEFT LoRA)
and reports official MuSiQue F1/EM alongside real vLLM TTFT (p50 / p95 / mean) and speedup.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import statistics
import sys
import time
from pathlib import Path

import torch
import yaml

from attuner.evaluate import evaluate
from attuner.export import export_merged_model, export_peft_lora
from attuner.io import read_jsonl, write_json
from attuner.plan import build_plan
from attuner.serving.kv_store import ArtifactKVStore, CachedSpan, content_hash


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def _destroy_llm(llm) -> None:
    try:
        if hasattr(llm, "llm_engine") and hasattr(llm.llm_engine, "engine_core"):
            llm.llm_engine.engine_core.shutdown()
    except Exception:
        pass
    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def run_weight_parity_check(base_model: Path, adapter_dir: Path, merged_model: Path) -> dict:
    """Verify Merged HF weights match PyTorch LoRA forward logits on a real prompt."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from attuner.lora import load_adapter

    tok = AutoTokenizer.from_pretrained(str(base_model), local_files_only=True)
    ids = tok("The capital of France is", return_tensors="pt").input_ids.cuda()

    m_base = AutoModelForCausalLM.from_pretrained(
        str(base_model), dtype=torch.bfloat16, local_files_only=True
    ).cuda().eval()
    # Match model_identifier check cleanly by loading via load_adapter_weights
    m_base._attuner_model_identifier = None
    ctrl = load_adapter(m_base, adapter_dir)
    with torch.no_grad():
        logits_lora = m_base(ids).logits.float().cpu()
    del ctrl, m_base
    gc.collect()
    torch.cuda.empty_cache()

    m_merged = AutoModelForCausalLM.from_pretrained(
        str(merged_model), dtype=torch.bfloat16, local_files_only=True
    ).cuda().eval()
    with torch.no_grad():
        logits_merged = m_merged(ids).logits.float().cpu()
    del m_merged
    gc.collect()
    torch.cuda.empty_cache()

    diff = (logits_lora - logits_merged).abs()
    top1_match = bool((logits_lora.argmax(-1) == logits_merged.argmax(-1)).all().item())
    return {
        "max_abs_logit_diff": float(diff.max().item()),
        "mean_abs_logit_diff": float(diff.mean().item()),
        "top1_token_exact_match": top1_match,
    }


def prepare_pic_store_and_layouts(
    rows: list[dict],
    tokenizer,
    base_model: Path,
    merged_model: Path,
    store_dir: Path,
    *,
    block_size: int = 16,
    max_model_len: int = 8192,
) -> tuple[list[dict], dict[str, int]]:
    """Populate position-independent base artifact KV & preamble/gap KV via vLLM save mode."""
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig

    if store_dir.exists():
        shutil.rmtree(store_dir)
    store_dir.mkdir(parents=True, exist_ok=True)
    store = ArtifactKVStore(store_dir, pin_memory=False)

    # 1. Build exact Attuner prompt plans and collect unique spans
    plans = [build_plan(tokenizer, row, enable_thinking=False) for row in rows]
    unique_artifacts: dict[str, list[int]] = {}
    unique_preambles: dict[str, list[int]] = {}
    unique_gaps: dict[str, list[int]] = {}

    prepared_items = []
    for row, plan in zip(rows, plans):
        tokens = list(plan.token_ids)
        segs = list(plan.segments)
        spans_base: list[CachedSpan] = []
        spans_att: list[CachedSpan] = []

        cursor = 0
        for idx, seg in enumerate(segs):
            if seg.start > cursor:
                gap_toks = tokens[cursor:seg.start]
                if cursor == 0:
                    k_b = content_hash(gap_toks, namespace="preamble_base")
                    k_a = content_hash(gap_toks, namespace="preamble_attuner")
                    unique_preambles[k_b] = gap_toks
                    unique_preambles[k_a] = gap_toks
                    spans_base.append(CachedSpan(cursor, seg.start, k_b, "preamble_base", "preamble"))
                    spans_att.append(CachedSpan(cursor, seg.start, k_a, "preamble_attuner", "preamble"))
                else:
                    k_b = content_hash(gap_toks, namespace="gap_base")
                    k_a = content_hash(gap_toks, namespace="gap_attuner")
                    unique_gaps[k_b] = gap_toks
                    unique_gaps[k_a] = gap_toks
                    spans_base.append(CachedSpan(cursor, seg.start, k_b, "gap_base", "gap"))
                    spans_att.append(CachedSpan(cursor, seg.start, k_a, "gap_attuner", "gap"))
            art_toks = list(seg.token_ids)
            k_art = content_hash(art_toks, namespace="artifact_base")
            unique_artifacts[k_art] = art_toks
            spans_base.append(CachedSpan(seg.start, seg.end, k_art, "artifact_base", "artifact"))
            spans_att.append(CachedSpan(seg.start, seg.end, k_art, "artifact_base", "artifact"))
            cursor = seg.end

        # Store full artifact prefix boundary; AttunerPICConnector dynamically aligns down to vLLM's block_size
        prefix_end = cursor
        prepared_items.append({
            "row": row,
            "token_ids": tokens,
            "prefix_end": prefix_end,
            "spans_base": spans_base,
            "spans_att": spans_att,
            "artifact_tokens": sum(s.token_count for s in segs),
        })

    # 2. Populate all base-model KV entries (artifacts + base preambles/gaps) using vLLM base model
    t0 = time.perf_counter()
    kv_save_base = KVTransferConfig(
        kv_connector="AttunerPICConnector",
        kv_connector_module_path="attuner.serving.vllm_pic_connector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "attuner_kv_store_dir": str(store_dir),
            "attuner_pic_mode": "save",
            "attuner_save_namespace": "artifact_base",
            "attuner_pin_memory": False,
        },
    )
    llm_base = LLM(
        model=str(base_model),
        dtype="bfloat16",
        max_model_len=max_model_len,
        gpu_memory_utilization=0.80,
        enable_prefix_caching=False,
        enforce_eager=False,
        kv_transfer_config=kv_save_base,
    )
    save_sp = SamplingParams(temperature=0.0, max_tokens=1)
    # Save artifacts in batches
    art_list = list(unique_artifacts.values())
    for i in range(0, len(art_list), 32):
        batch = [{"prompt_token_ids": t} for t in art_list[i:i + 32]]
        llm_base.generate(batch, save_sp, use_tqdm=False)

    # Save base preambles & gaps with explicit namespace extra_args
    for ns, pool in (
        ("preamble_base", {k: v for k, v in unique_preambles.items() if k == content_hash(v, "preamble_base")}),
        ("gap_base", {k: v for k, v in unique_gaps.items() if k == content_hash(v, "gap_base")}),
    ):
        if pool:
            sp_ns = SamplingParams(
                temperature=0.0, max_tokens=1,
                extra_args={"attuner_save_chunk": True, "attuner_save_namespace": ns},
            )
            llm_base.generate([{"prompt_token_ids": t} for t in pool.values()], sp_ns, use_tqdm=False)
    _destroy_llm(llm_base)
    base_build_s = time.perf_counter() - t0

    # 3. Populate Attuner preambles & gaps (tiny: usually 1 unique preamble + 1 unique '\n' gap!)
    t1 = time.perf_counter()
    kv_save_att = KVTransferConfig(
        kv_connector="AttunerPICConnector",
        kv_connector_module_path="attuner.serving.vllm_pic_connector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "attuner_kv_store_dir": str(store_dir),
            "attuner_pic_mode": "save",
            "attuner_save_namespace": "preamble_attuner",
            "attuner_pin_memory": False,
        },
    )
    llm_att = LLM(
        model=str(merged_model),
        dtype="bfloat16",
        max_model_len=max_model_len,
        gpu_memory_utilization=0.80,
        enable_prefix_caching=False,
        enforce_eager=False,
        kv_transfer_config=kv_save_att,
    )
    for ns, pool in (
        ("preamble_attuner", {k: v for k, v in unique_preambles.items() if k == content_hash(v, "preamble_attuner")}),
        ("gap_attuner", {k: v for k, v in unique_gaps.items() if k == content_hash(v, "gap_attuner")}),
    ):
        if pool:
            sp_ns = SamplingParams(
                temperature=0.0, max_tokens=1,
                extra_args={"attuner_save_chunk": True, "attuner_save_namespace": ns},
            )
            llm_att.generate([{"prompt_token_ids": t} for t in pool.values()], sp_ns, use_tqdm=False)
    _destroy_llm(llm_att)
    att_preamble_s = time.perf_counter() - t1

    stats = {
        "unique_artifacts": len(unique_artifacts),
        "unique_preambles": len(unique_preambles) // 2,
        "unique_gaps": len(unique_gaps) // 2,
        "offline_artifact_build_seconds": round(base_build_s, 2),
        "offline_attuner_preamble_seconds": round(att_preamble_s, 2),
    }
    return prepared_items, stats


def register_layouts_for_mode(prepared_items: list[dict], store_dir: Path, *, use_attuner_preamble: bool) -> None:
    store = ArtifactKVStore(store_dir, pin_memory=False)
    for item in prepared_items:
        spans = item["spans_att"] if use_attuner_preamble else item["spans_base"]
        store.register_layout(item["token_ids"], spans, item["prefix_end"])


def eval_vllm_mode(
    mode_name: str,
    model_path: Path,
    prepared_items: list[dict],
    config: dict,
    out_dir: Path,
    *,
    store_dir: Path | None = None,
    peft_dir: Path | None = None,
    max_model_len: int = 8192,
    ttft_warmup: int = 10,
    ttft_samples: int = 100,
    max_new_tokens: int = 512,
) -> dict:
    """Measure both quality (full greedy generation) and true TTFT (max_tokens=1) on vLLM."""
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig
    from vllm.lora.request import LoRARequest

    llm_kwargs = dict(
        model=str(model_path),
        dtype="bfloat16",
        max_model_len=max_model_len,
        block_size=16,
        gpu_memory_utilization=0.80,
        enable_prefix_caching=False,
        enforce_eager=False,
    )
    if store_dir is not None:
        llm_kwargs["kv_transfer_config"] = KVTransferConfig(
            kv_connector="AttunerPICConnector",
            kv_connector_module_path="attuner.serving.vllm_pic_connector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "attuner_kv_store_dir": str(store_dir),
                "attuner_pic_mode": "load",
                "attuner_pin_memory": True,
                "attuner_preload_ram": True,
            },
        )
    lora_req = None
    if peft_dir is not None:
        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = 16
        lora_req = LoRARequest("attuner", 1, str(peft_dir))

    print(f"[bench] Loading vLLM engine for {mode_name} ...", flush=True)
    llm = LLM(**llm_kwargs)

    # 1. Warmup + True TTFT measurement (batch_size=1, max_tokens=1, CUDA-synced wall time)
    sp_ttft = SamplingParams(temperature=0.0, max_tokens=1)
    for item in prepared_items[:ttft_warmup]:
        llm.generate([{"prompt_token_ids": item["token_ids"]}], sp_ttft, lora_request=lora_req, use_tqdm=False)
    torch.cuda.synchronize()

    ttft_ms_list: list[float] = []
    for item in prepared_items[:ttft_samples]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        llm.generate([{"prompt_token_ids": item["token_ids"]}], sp_ttft, lora_request=lora_req, use_tqdm=False)
        torch.cuda.synchronize()
        ttft_ms_list.append((time.perf_counter() - t0) * 1000.0)

    # 2. Quality generation (greedy, max_new_tokens=512, batch=16 for speed on vLLM)
    sp_qual = SamplingParams(temperature=0.0, max_tokens=max_new_tokens)
    t_q = time.perf_counter()
    preds = []
    for i in range(0, len(prepared_items), 16):
        chunk = prepared_items[i:i + 16]
        outs = llm.generate(
            [{"prompt_token_ids": it["token_ids"]} for it in chunk],
            sp_qual,
            lora_request=lora_req,
            use_tqdm=False,
        )
        for it, o in zip(chunk, outs):
            out0 = o.outputs[0]
            preds.append({
                "instance_id": it["row"]["instance_id"],
                "dataset": "musique",
                "method": mode_name,
                "raw_output": out0.text,
                "finish_reason": out0.finish_reason,
                "output_tokens": len(out0.token_ids),
            })
    qual_s = time.perf_counter() - t_q
    _destroy_llm(llm)

    mode_dir = out_dir / mode_name
    mode_dir.mkdir(parents=True, exist_ok=True)
    with (mode_dir / "predictions.jsonl").open("w") as f:
        for r in preds:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    eval_res = evaluate(config, "musique", mode_dir, [it["row"] for it in prepared_items])

    res = {
        "mode": mode_name,
        "n_quality": len(prepared_items),
        "n_ttft": len(ttft_ms_list),
        "metrics": eval_res["metrics"],
        "ttft_p50_ms": round(statistics.median(ttft_ms_list), 2),
        "ttft_p95_ms": round(_percentile(ttft_ms_list, 95), 2),
        "ttft_mean_ms": round(statistics.mean(ttft_ms_list), 2),
        "quality_gen_seconds": round(qual_s, 1),
    }
    print(f"[bench] {mode_name} DONE: {json.dumps(res, ensure_ascii=False)}", flush=True)
    return res


def run_vllm_scaling_benchmark(
    base_model: Path,
    merged_model: Path,
    peft_dir: Path,
    dev_jsonl: Path,
    scale_store_dir: Path,
    *,
    context_lengths: tuple[int, ...] = (512, 2048, 4096, 8192),
    output_lengths: tuple[int, ...] = (32, 128),
    reps: int = 8,
    max_model_len: int = 9216,
) -> dict:
    """Measure warm pinned-RAM TTFT, TPOT, and E2E latency scaling on vLLM V1."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig
    from vllm.lora.request import LoRARequest

    tok = AutoTokenizer.from_pretrained(str(base_model), local_files_only=True)
    docs_src = read_jsonl(dev_jsonl)[:80]
    chunks: list[list[int]] = []
    for row in docs_src:
        for a in row["artifacts"]:
            ids = tok.encode(a["content"], add_special_tokens=False)
            if len(ids) >= 120:
                chunks.append(ids[:256])
            if len(chunks) >= 64:
                break
        if len(chunks) >= 64:
            break

    preamble = tok.encode(
        "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nDocuments:\n",
        add_special_tokens=False,
    )[:32]
    question = tok.encode(
        "\nQuestion: Based on the documents above, who attended the same university and in what year?<|im_end|>\n<|im_start|>assistant\n",
        add_special_tokens=False,
    )

    if scale_store_dir.exists():
        shutil.rmtree(scale_store_dir)
    scale_store_dir.mkdir(parents=True, exist_ok=True)
    store = ArtifactKVStore(scale_store_dir, pin_memory=False)

    # 1. Populate offline base-model chunks + Attuner preamble
    kv_save_base = KVTransferConfig(
        kv_connector="AttunerPICConnector",
        kv_connector_module_path="attuner.serving.vllm_pic_connector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "attuner_kv_store_dir": str(scale_store_dir),
            "attuner_pic_mode": "save",
            "attuner_save_namespace": "artifact_base",
            "attuner_pin_memory": False,
        },
    )
    llm_base = LLM(
        model=str(base_model),
        dtype="bfloat16",
        max_model_len=max_model_len,
        gpu_memory_utilization=0.80,
        enable_prefix_caching=False,
        kv_transfer_config=kv_save_base,
    )
    sp_save = SamplingParams(temperature=0.0, max_tokens=1)
    for i in range(0, len(chunks), 8):
        llm_base.generate([{"prompt_token_ids": c} for c in chunks[i:i + 8]], sp_save, use_tqdm=False)
    _destroy_llm(llm_base)

    kv_save_att = KVTransferConfig(
        kv_connector="AttunerPICConnector",
        kv_connector_module_path="attuner.serving.vllm_pic_connector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "attuner_kv_store_dir": str(scale_store_dir),
            "attuner_pic_mode": "save",
            "attuner_save_namespace": "preamble_attuner",
            "attuner_pin_memory": False,
        },
    )
    llm_att = LLM(
        model=str(merged_model),
        dtype="bfloat16",
        max_model_len=max_model_len,
        gpu_memory_utilization=0.80,
        enable_prefix_caching=False,
        kv_transfer_config=kv_save_att,
    )
    llm_att.generate([{"prompt_token_ids": preamble}], sp_save, use_tqdm=False)
    _destroy_llm(llm_att)

    prompts: dict[int, tuple[list[int], int]] = {}
    pre_key = content_hash(preamble, "preamble_attuner")
    for tgt in context_lengths:
        tokens = list(preamble)
        spans = [CachedSpan(0, len(preamble), pre_key, "preamble_attuner", "preamble")]
        ci = 0
        while len(tokens) < tgt:
            c = chunks[ci % len(chunks)]
            take = min(len(c), tgt - len(tokens))
            start = len(tokens)
            tokens.extend(c[:take])
            spans.append(CachedSpan(start, start + take, content_hash(c, "artifact_base"), "artifact_base", "artifact"))
            ci += 1
        prefix_end = len(tokens)
        tokens.extend(question)
        store.register_layout(tokens, spans, prefix_end)
        prompts[tgt] = (tokens, prefix_end)

    def _bench_mode(name: str, model_path: Path, use_pic: bool, peft_path: Path | None = None) -> dict:
        kwargs = dict(
            model=str(model_path),
            dtype="bfloat16",
            max_model_len=max_model_len,
            block_size=16,
            gpu_memory_utilization=0.80,
            enable_prefix_caching=False,
        )
        if use_pic:
            kwargs["kv_transfer_config"] = KVTransferConfig(
                kv_connector="AttunerPICConnector",
                kv_connector_module_path="attuner.serving.vllm_pic_connector",
                kv_role="kv_both",
                kv_connector_extra_config={
                    "attuner_kv_store_dir": str(scale_store_dir),
                    "attuner_pic_mode": "load",
                    "attuner_pin_memory": True,
                    "attuner_preload_ram": True,
                },
            )
        lora_req = None
        if peft_path is not None:
            kwargs["enable_lora"] = True
            kwargs["max_lora_rank"] = 16
            lora_req = LoRARequest("attuner", 1, str(peft_path))
        llm = LLM(**kwargs)
        sp1 = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
        out: dict[str, dict] = {}
        for tgt in context_lengths:
            tokens, prefix_end = prompts[tgt]
            for _ in range(3):
                llm.generate([{"prompt_token_ids": tokens}], sp1, lora_request=lora_req, use_tqdm=False)
            torch.cuda.synchronize()
            ttfts = []
            for _ in range(reps):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                llm.generate([{"prompt_token_ids": tokens}], sp1, lora_request=lora_req, use_tqdm=False)
                torch.cuda.synchronize()
                ttfts.append((time.perf_counter() - t0) * 1000.0)
            ttft_p50 = statistics.median(ttfts)
            row_res: dict[str, float | int] = {
                "prompt_tokens": len(tokens),
                "planned_cached_tokens": prefix_end if use_pic else 0,
                "ttft_p50_ms": round(ttft_p50, 2),
                "ttft_mean_ms": round(statistics.mean(ttfts), 2),
            }
            for n_out in output_lengths:
                sp_n = SamplingParams(temperature=0.0, max_tokens=n_out, ignore_eos=True)
                llm.generate([{"prompt_token_ids": tokens}], sp_n, lora_request=lora_req, use_tqdm=False)
                torch.cuda.synchronize()
                e2es = []
                for _ in range(reps):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    llm.generate([{"prompt_token_ids": tokens}], sp_n, lora_request=lora_req, use_tqdm=False)
                    torch.cuda.synchronize()
                    e2es.append((time.perf_counter() - t0) * 1000.0)
                e2e_p50 = statistics.median(e2es)
                row_res[f"e2e_{n_out}_p50_ms"] = round(e2e_p50, 2)
                row_res[f"tpot_{n_out}_ms"] = round((e2e_p50 - ttft_p50) / max(1, n_out - 1), 2)
            out[str(tgt)] = row_res
            print(f"[vllm-scale] {name} ctx={tgt}: {json.dumps(row_res)}", flush=True)
        _destroy_llm(llm)
        return out

    scaling = {
        "vllm_full": _bench_mode("vllm_full", base_model, False),
        "vllm_pic_attuner_merged": _bench_mode("vllm_pic_attuner_merged", merged_model, True),
        "vllm_pic_attuner_lora": _bench_mode("vllm_pic_attuner_lora", base_model, True, peft_path=peft_dir),
    }
    for tgt in map(str, context_lengths):
        f = scaling["vllm_full"][tgt]
        for m in ("vllm_pic_attuner_merged", "vllm_pic_attuner_lora"):
            r = scaling[m][tgt]
            r["ttft_speedup"] = round(f["ttft_p50_ms"] / r["ttft_p50_ms"], 2)
            for n_out in output_lengths:
                r[f"e2e_{n_out}_speedup"] = round(f[f"e2e_{n_out}_p50_ms"] / r[f"e2e_{n_out}_p50_ms"], 2)
    return scaling


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dev-jsonl", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/attuner_vllm_work"))
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--ttft-samples", type=int, default=100)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--run-e2e-scaling", action="store_true", help="Also run 512..8192 warm-RAM TTFT/TPOT/E2E scaling")
    parser.add_argument("--skip-quality", action="store_true", help="Skip MuSiQue 200 quality pass (e.g., when running scaling only)")
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    merged_dir = args.work_dir / "merged_model"
    peft_dir = args.work_dir / "peft_lora"
    store_dir = args.work_dir / "kv_store"

    if not (merged_dir / "attuner_merge_manifest.json").is_file():
        print("[bench] Step 1: Exporting Merged HF ...", flush=True)
        export_merged_model(args.base_model, args.adapter, merged_dir, overwrite=True)
    if not (peft_dir / "adapter_config.json").is_file():
        print("[bench] Step 1b: Exporting PEFT LoRA ...", flush=True)
        export_peft_lora(args.adapter, peft_dir, base_model_name_or_path=str(args.base_model), overwrite=True)

    if not args.skip_quality:
        print("[bench] Step 2: Running PyTorch LoRA vs Merged HF weight parity check ...", flush=True)
        parity = run_weight_parity_check(args.base_model, args.adapter, merged_dir)
        print("[bench] Parity:", json.dumps(parity), flush=True)

        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(str(args.base_model), local_files_only=True)
        config = yaml.safe_load(args.config.read_text())
        rows = read_jsonl(args.dev_jsonl)[:args.limit]

        print(f"[bench] Step 3: Populating offline position-independent artifact KV store ({len(rows)} prompts) ...", flush=True)
        prepared_items, store_stats = prepare_pic_store_and_layouts(
            rows,
            tokenizer,
            args.base_model,
            merged_dir,
            store_dir,
            max_model_len=args.max_model_len,
        )
        print("[bench] Store stats:", json.dumps(store_stats), flush=True)

        results = {}
        # 1. Full
        results["vllm_full"] = eval_vllm_mode(
            "vllm_full", args.base_model, prepared_items, config, args.output_dir,
            store_dir=None, peft_dir=None, max_model_len=args.max_model_len, ttft_samples=min(args.ttft_samples, len(rows)),
        )
        # 2. PIC (Base)
        register_layouts_for_mode(prepared_items, store_dir, use_attuner_preamble=False)
        results["vllm_pic"] = eval_vllm_mode(
            "vllm_pic", args.base_model, prepared_items, config, args.output_dir,
            store_dir=store_dir, peft_dir=None, max_model_len=args.max_model_len, ttft_samples=min(args.ttft_samples, len(rows)),
        )
        # 3. PIC + Attuner (Merged HF — zero LoRA overhead)
        register_layouts_for_mode(prepared_items, store_dir, use_attuner_preamble=True)
        results["vllm_pic_attuner_merged"] = eval_vllm_mode(
            "vllm_pic_attuner_merged", merged_dir, prepared_items, config, args.output_dir,
            store_dir=store_dir, peft_dir=None, max_model_len=args.max_model_len, ttft_samples=min(args.ttft_samples, len(rows)),
        )
        # 4. PIC + Attuner (Single-Engine PEFT LoRA)
        results["vllm_pic_attuner_lora"] = eval_vllm_mode(
            "vllm_pic_attuner_lora", args.base_model, prepared_items, config, args.output_dir,
            store_dir=store_dir, peft_dir=peft_dir, max_model_len=args.max_model_len, ttft_samples=min(args.ttft_samples, len(rows)),
        )

        full_p50 = results["vllm_full"]["ttft_p50_ms"]
        for k, v in results.items():
            v["ttft_speedup_vs_full"] = round(full_p50 / v["ttft_p50_ms"], 2) if v["ttft_p50_ms"] > 0 else None

        # Compare merged vs PEFT LoRA exact output agreement
        m_preds = [json.loads(l)["raw_output"] for l in (args.output_dir / "vllm_pic_attuner_merged/predictions.jsonl").read_text().splitlines() if l.strip()]
        l_preds = [json.loads(l)["raw_output"] for l in (args.output_dir / "vllm_pic_attuner_lora/predictions.jsonl").read_text().splitlines() if l.strip()]
        exact_match_rate = sum(a == b for a, b in zip(m_preds, l_preds)) / max(1, len(m_preds))

        summary = {
            "weight_parity": parity,
            "merged_vs_peft_exact_output_match": round(exact_match_rate, 4),
            "store_stats": store_stats,
            "results": results,
        }
        write_json(args.output_dir / "vllm_pic_attuner_benchmark.json", summary)
        print("\n=== FINAL VLLM PIC + ATTUNER BENCHMARK SUMMARY ===", flush=True)
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)

    if args.run_e2e_scaling:
        scaling = run_vllm_scaling_benchmark(
            args.base_model,
            merged_dir,
            peft_dir,
            args.dev_jsonl,
            args.work_dir / "scale_kv_store",
        )
        write_json(args.output_dir / "vllm_e2e_scaling.json", scaling)
        print("\n=== FINAL VLLM TTFT / TPOT / E2E SCALING ===", flush=True)
        print(json.dumps(scaling, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
