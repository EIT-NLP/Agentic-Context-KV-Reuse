"""End-to-end SGLang + Attuner PIC benchmark & parity verification harness.

Evaluates four serving configurations on stock SGLang (RadixAttention + CUDA Graphs):
1. ``sglang_full``: Full causal prefill (``disable_radix_cache=True``) — quality & TTFT baseline.
2. ``sglang_pic``: Base model + ``AttunerPICRadixCache`` (0% artifact recomputation).
3. ``sglang_pic_attuner_merged``: Base-cached artifact KV + Merged Attuner online (0% LoRA overhead).
4. ``sglang_pic_attuner_lora``: Single-engine SGLang (``enable_lora=True``) — Base builds cold
   artifact KV, ``lora_path="attuner"`` runs online prefill & decode.

Measures official MuSiQue F1/EM, Merged vs PEFT exact output agreement, and warm pinned-RAM
TTFT / TPOT / E2E scaling across 512–8192 context tokens and 32–128 output tokens.
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import statistics
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from attuner.evaluate import evaluate
from attuner.export import export_merged_model, export_peft_lora
from attuner.io import read_jsonl, write_json
from attuner.plan import build_plan
from attuner.serving.kv_store import ArtifactKVStore, CachedSpan, content_hash
from attuner.serving.sglang_pic_adapter import SGLangPICConfig, sglang_pic_env


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = (len(s) - 1) * (p / 100.0)
    f = int(k)
    c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)


def _shutdown_engine(engine: Any) -> None:
    try:
        engine.shutdown()
    except Exception:
        pass
    del engine
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _extract_sglang_text(out: dict[str, Any]) -> tuple[str, str, int]:
    text = str(out.get("text", ""))
    meta = out.get("meta_info") or {}
    finish = meta.get("finish_reason")
    if isinstance(finish, dict):
        finish_str = str(finish.get("type", finish))
    else:
        finish_str = str(finish or "")
    comp_tokens = int(meta.get("completion_tokens", 0))
    return text, finish_str, comp_tokens


def prepare_sglang_pic_store(
    rows: list[dict],
    tokenizer: Any,
    base_model: Path,
    merged_model: Path,
    store_dir: Path,
    *,
    context_length: int = 8192,
    mem_fraction_static: float = 0.72,
    reuse_existing_store: bool = False,
) -> tuple[list[dict], dict[str, Any]]:
    """Populate position-independent base artifact KV & preamble/gap KV via SGLang save mode."""
    import sglang as sgl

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
        for seg in segs:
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

        prepared_items.append({
            "row": row,
            "token_ids": tokens,
            "prefix_end": cursor,
            "spans_base": spans_base,
            "spans_att": spans_att,
            "artifact_tokens": sum(s.token_count for s in segs),
        })

    if reuse_existing_store and store_dir.is_dir():
        store = ArtifactKVStore(store_dir, pin_memory=False)
        missing = [k for k in unique_artifacts if not store.has(k)]
        if not missing:
            return prepared_items, {
                "unique_artifacts": len(unique_artifacts),
                "unique_preambles": len(unique_preambles) // 2,
                "unique_gaps": len(unique_gaps) // 2,
                "reused_existing_store": True,
            }
    elif store_dir.exists() and not reuse_existing_store:
        shutil.rmtree(store_dir)
    store_dir.mkdir(parents=True, exist_ok=True)

    sp_save = {"temperature": 0.0, "max_new_tokens": 1}

    def _run_save_pass(model_path: Path, namespace: str, token_lists: list[list[int]]) -> float:
        if not token_lists:
            return 0.0
        t0 = time.perf_counter()
        cfg = SGLangPICConfig(
            kv_store_dir=str(store_dir),
            mode="save",
            save_namespace=namespace,
            pin_memory=False,
            preload_ram=False,
        )
        with sglang_pic_env(cfg):
            eng = sgl.Engine(
                model_path=str(model_path),
                dtype="bfloat16",
                context_length=context_length,
                mem_fraction_static=mem_fraction_static,
                page_size=1,
                log_level="warning",
            )
            for i in range(0, len(token_lists), 32):
                batch = token_lists[i:i + 32]
                eng.generate(input_ids=batch, sampling_params=sp_save)
            _shutdown_engine(eng)
        return time.perf_counter() - t0

    # Save base artifacts, base preambles, base gaps
    base_s = _run_save_pass(base_model, "artifact_base", list(unique_artifacts.values()))
    base_pre = [v for k, v in unique_preambles.items() if k == content_hash(v, "preamble_base")]
    base_gap = [v for k, v in unique_gaps.items() if k == content_hash(v, "gap_base")]
    base_s += _run_save_pass(base_model, "preamble_base", base_pre)
    base_s += _run_save_pass(base_model, "gap_base", base_gap)

    # Save Attuner preambles & gaps (tiny)
    att_pre = [v for k, v in unique_preambles.items() if k == content_hash(v, "preamble_attuner")]
    att_gap = [v for k, v in unique_gaps.items() if k == content_hash(v, "gap_attuner")]
    att_s = _run_save_pass(merged_model, "preamble_attuner", att_pre)
    att_s += _run_save_pass(merged_model, "gap_attuner", att_gap)

    stats = {
        "unique_artifacts": len(unique_artifacts),
        "unique_preambles": len(unique_preambles) // 2,
        "unique_gaps": len(unique_gaps) // 2,
        "offline_artifact_build_seconds": round(base_s, 2),
        "offline_attuner_preamble_seconds": round(att_s, 2),
        "reused_existing_store": False,
    }
    return prepared_items, stats


def register_layouts_for_mode(prepared_items: list[dict], store_dir: Path, *, use_attuner_preamble: bool) -> None:
    store = ArtifactKVStore(store_dir, pin_memory=False)
    for item in prepared_items:
        spans = item["spans_att"] if use_attuner_preamble else item["spans_base"]
        store.register_layout(item["token_ids"], spans, item["prefix_end"])


def eval_sglang_mode(
    mode_name: str,
    model_path: Path,
    prepared_items: list[dict],
    config: dict,
    out_dir: Path,
    *,
    store_dir: Path | None = None,
    peft_dir: Path | None = None,
    context_length: int = 8192,
    mem_fraction_static: float = 0.72,
    ttft_warmup: int = 10,
    ttft_samples: int = 100,
    max_new_tokens: int = 512,
) -> dict:
    """Measure quality (full greedy generation) and true cold-L1 TTFT on SGLang."""
    import sglang as sgl

    eng_kwargs: dict[str, Any] = dict(
        model_path=str(model_path),
        dtype="bfloat16",
        context_length=context_length,
        mem_fraction_static=mem_fraction_static,
        page_size=1,
        log_level="warning",
    )
    if store_dir is None:
        eng_kwargs["disable_radix_cache"] = True

    lora_path_arg: str | None = None
    if peft_dir is not None:
        eng_kwargs["enable_lora"] = True
        eng_kwargs["max_lora_rank"] = 16
        eng_kwargs["max_loras_per_batch"] = 2
        eng_kwargs["lora_paths"] = {"attuner": str(peft_dir)}
        lora_path_arg = "attuner"

    print(f"[sglang-bench] Loading SGLang engine for {mode_name} ...", flush=True)
    ctx = (
        sglang_pic_env(
            SGLangPICConfig(
                kv_store_dir=str(store_dir),
                mode="load",
                pin_memory=True,
                preload_ram=True,
            )
        )
        if store_dir is not None
        else None
    )

    if ctx is not None:
        ctx.__enter__()
    try:
        engine = sgl.Engine(**eng_kwargs)
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)

    def _gen_one(token_ids: list[int], sp: dict[str, Any]) -> dict[str, Any]:
        kw: dict[str, Any] = {"input_ids": token_ids, "sampling_params": sp}
        if lora_path_arg is not None:
            kw["lora_path"] = lora_path_arg
        return engine.generate(**kw)

    # 1. Warmup + True Cold-L1 / Warm-L2 TTFT measurement (batch=1, max_new_tokens=1)
    sp_ttft = {"temperature": 0.0, "max_new_tokens": 1}
    for item in prepared_items[:ttft_warmup]:
        _gen_one(item["token_ids"], sp_ttft)
    if store_dir is not None and hasattr(engine, "flush_cache"):
        engine.flush_cache()
    torch.cuda.synchronize()

    ttft_ms_list: list[float] = []
    for item in prepared_items[:ttft_samples]:
        if store_dir is not None and hasattr(engine, "flush_cache"):
            engine.flush_cache()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _gen_one(item["token_ids"], sp_ttft)
        torch.cuda.synchronize()
        ttft_ms_list.append((time.perf_counter() - t0) * 1000.0)

    # 2. Quality generation (greedy, max_new_tokens=512, batch=16)
    if store_dir is not None and hasattr(engine, "flush_cache"):
        engine.flush_cache()
    sp_qual = {"temperature": 0.0, "max_new_tokens": max_new_tokens}
    t_q = time.perf_counter()
    preds = []
    for i in range(0, len(prepared_items), 16):
        chunk = prepared_items[i:i + 16]
        kw: dict[str, Any] = {
            "input_ids": [it["token_ids"] for it in chunk],
            "sampling_params": sp_qual,
        }
        if lora_path_arg is not None:
            kw["lora_path"] = [lora_path_arg] * len(chunk)
        outs = engine.generate(**kw)
        for it, out in zip(chunk, outs):
            text, finish_str, comp_toks = _extract_sglang_text(out)
            preds.append({
                "instance_id": it["row"]["instance_id"],
                "dataset": "musique",
                "method": mode_name,
                "raw_output": text,
                "finish_reason": finish_str,
                "output_tokens": comp_toks,
            })
    qual_s = time.perf_counter() - t_q
    _shutdown_engine(engine)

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
    print(f"[sglang-bench] {mode_name} DONE: {json.dumps(res, ensure_ascii=False)}", flush=True)
    return res


def run_sglang_scaling_benchmark(
    base_model: Path,
    merged_model: Path,
    peft_dir: Path,
    dev_jsonl: Path,
    scale_store_dir: Path,
    *,
    context_lengths: tuple[int, ...] = (512, 2048, 4096, 8192),
    output_lengths: tuple[int, ...] = (32, 128),
    reps: int = 8,
    context_length: int = 9216,
    mem_fraction_static: float = 0.72,
    reuse_existing_store: bool = False,
) -> dict:
    """Measure warm pinned-RAM (Cold-L1/Warm-L2) + Warm-L1 TTFT, TPOT, and E2E scaling on SGLang."""
    import sglang as sgl
    from transformers import AutoTokenizer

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

    store = ArtifactKVStore(scale_store_dir, pin_memory=False)
    need_build = not reuse_existing_store or not all(
        store.has(content_hash(c, "artifact_base")) for c in chunks
    ) or not store.has(content_hash(preamble, "preamble_attuner"))

    if need_build:
        if scale_store_dir.exists():
            shutil.rmtree(scale_store_dir)
        scale_store_dir.mkdir(parents=True, exist_ok=True)
        store = ArtifactKVStore(scale_store_dir, pin_memory=False)
        sp_save = {"temperature": 0.0, "max_new_tokens": 1}

        with sglang_pic_env(
            SGLangPICConfig(str(scale_store_dir), mode="save", save_namespace="artifact_base", pin_memory=False, preload_ram=False)
        ):
            eng = sgl.Engine(
                model_path=str(base_model),
                dtype="bfloat16",
                context_length=context_length,
                mem_fraction_static=mem_fraction_static,
                page_size=1,
                log_level="warning",
            )
            eng.generate(input_ids=chunks, sampling_params=sp_save)
            _shutdown_engine(eng)

        with sglang_pic_env(
            SGLangPICConfig(str(scale_store_dir), mode="save", save_namespace="preamble_attuner", pin_memory=False, preload_ram=False)
        ):
            eng = sgl.Engine(
                model_path=str(merged_model),
                dtype="bfloat16",
                context_length=context_length,
                mem_fraction_static=mem_fraction_static,
                page_size=1,
                log_level="warning",
            )
            eng.generate(input_ids=[preamble], sampling_params=sp_save)
            _shutdown_engine(eng)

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
        eng_kwargs: dict[str, Any] = dict(
            model_path=str(model_path),
            dtype="bfloat16",
            context_length=context_length,
            mem_fraction_static=mem_fraction_static,
            page_size=1,
            log_level="warning",
        )
        if not use_pic:
            eng_kwargs["disable_radix_cache"] = True
        lora_path_arg: str | None = None
        if peft_path is not None:
            eng_kwargs["enable_lora"] = True
            eng_kwargs["max_lora_rank"] = 16
            eng_kwargs["max_loras_per_batch"] = 2
            eng_kwargs["lora_paths"] = {"attuner": str(peft_path)}
            lora_path_arg = "attuner"

        if use_pic:
            with sglang_pic_env(SGLangPICConfig(str(scale_store_dir), mode="load", pin_memory=True, preload_ram=True)):
                eng = sgl.Engine(**eng_kwargs)
        else:
            eng = sgl.Engine(**eng_kwargs)

        def _call(tokens: list[int], sp: dict[str, Any]) -> None:
            kw: dict[str, Any] = {"input_ids": tokens, "sampling_params": sp}
            if lora_path_arg is not None:
                kw["lora_path"] = lora_path_arg
            eng.generate(**kw)

        sp1 = {"temperature": 0.0, "max_new_tokens": 1, "ignore_eos": True}
        out: dict[str, dict] = {}
        for tgt in context_lengths:
            tokens, prefix_end = prompts[tgt]
            for _ in range(3):
                if use_pic and hasattr(eng, "flush_cache"):
                    eng.flush_cache()
                _call(tokens, sp1)
            torch.cuda.synchronize()

            # Cold-L1 / Warm-L2 Pinned-RAM PIC TTFT (flushed GPU RadixCache before every rep)
            ttfts = []
            for _ in range(reps):
                if use_pic and hasattr(eng, "flush_cache"):
                    eng.flush_cache()
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _call(tokens, sp1)
                torch.cuda.synchronize()
                ttfts.append((time.perf_counter() - t0) * 1000.0)
            ttft_p50 = statistics.median(ttfts)

            row_res: dict[str, float | int] = {
                "prompt_tokens": len(tokens),
                "cached_tokens": prefix_end if use_pic else 0,
                "ttft_p50_ms": round(ttft_p50, 2),
                "ttft_mean_ms": round(statistics.mean(ttfts), 2),
            }

            # Optional Warm-L1 GPU RadixCache hit TTFT (no flush_cache)
            if use_pic:
                _call(tokens, sp1)
                torch.cuda.synchronize()
                l1_ttfts = []
                for _ in range(reps):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    _call(tokens, sp1)
                    torch.cuda.synchronize()
                    l1_ttfts.append((time.perf_counter() - t0) * 1000.0)
                row_res["ttft_warm_l1_gpu_p50_ms"] = round(statistics.median(l1_ttfts), 2)

            for n_out in output_lengths:
                sp_n = {"temperature": 0.0, "max_new_tokens": n_out, "ignore_eos": True}
                if use_pic and hasattr(eng, "flush_cache"):
                    eng.flush_cache()
                _call(tokens, sp_n)
                torch.cuda.synchronize()
                e2es = []
                for _ in range(reps):
                    if use_pic and hasattr(eng, "flush_cache"):
                        eng.flush_cache()
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    _call(tokens, sp_n)
                    torch.cuda.synchronize()
                    e2es.append((time.perf_counter() - t0) * 1000.0)
                e2e_p50 = statistics.median(e2es)
                row_res[f"e2e_{n_out}_p50_ms"] = round(e2e_p50, 2)
                row_res[f"tpot_{n_out}_ms"] = round((e2e_p50 - ttft_p50) / max(1, n_out - 1), 2)
            out[str(tgt)] = row_res
            print(f"[sglang-scale] {name} ctx={tgt}: {json.dumps(row_res)}", flush=True)
        _shutdown_engine(eng)
        return out

    scaling = {
        "sglang_full": _bench_mode("sglang_full", base_model, False),
        "sglang_pic_attuner_merged": _bench_mode("sglang_pic_attuner_merged", merged_model, True),
        "sglang_pic_attuner_lora": _bench_mode("sglang_pic_attuner_lora", base_model, True, peft_path=peft_dir),
    }
    for tgt in map(str, context_lengths):
        f = scaling["sglang_full"][tgt]
        for m in ("sglang_pic_attuner_merged", "sglang_pic_attuner_lora"):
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
    parser.add_argument("--work-dir", type=Path, default=Path("/tmp/attuner_sglang_work"))
    parser.add_argument("--kv-store-dir", type=Path, default=None, help="Optional shared ArtifactKVStore directory")
    parser.add_argument("--reuse-store", action="store_true", help="Reuse existing KV store (e.g. built by vLLM)")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--ttft-samples", type=int, default=100)
    parser.add_argument("--context-length", type=int, default=8192)
    parser.add_argument("--run-e2e-scaling", action="store_true")
    parser.add_argument("--skip-quality", action="store_true")
    args = parser.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.work_dir.mkdir(parents=True, exist_ok=True)

    merged_dir = args.work_dir / "merged_model"
    peft_dir = args.work_dir / "peft_lora"
    store_dir = args.kv_store_dir or (args.work_dir / "kv_store")

    if not (merged_dir / "attuner_merge_manifest.json").is_file():
        print("[sglang-bench] Exporting Merged HF weights ...", flush=True)
        export_merged_model(args.base_model, args.adapter, merged_dir, overwrite=True)
    if not (peft_dir / "adapter_config.json").is_file():
        print("[sglang-bench] Exporting PEFT LoRA adapter ...", flush=True)
        export_peft_lora(args.adapter, peft_dir, base_model_name_or_path=str(args.base_model), overwrite=True)

    if not args.skip_quality:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(args.base_model), local_files_only=True)
        config = yaml.safe_load(args.config.read_text())
        rows = read_jsonl(args.dev_jsonl)[:args.limit]

        print(f"[sglang-bench] Preparing offline PIC store ({len(rows)} prompts) ...", flush=True)
        prepared_items, store_stats = prepare_sglang_pic_store(
            rows,
            tokenizer,
            args.base_model,
            merged_dir,
            store_dir,
            context_length=args.context_length,
            reuse_existing_store=args.reuse_store,
        )
        print("[sglang-bench] Store stats:", json.dumps(store_stats), flush=True)

        results = {}
        results["sglang_full"] = eval_sglang_mode(
            "sglang_full", args.base_model, prepared_items, config, args.output_dir,
            store_dir=None, peft_dir=None, context_length=args.context_length, ttft_samples=min(args.ttft_samples, len(rows)),
        )
        register_layouts_for_mode(prepared_items, store_dir, use_attuner_preamble=False)
        results["sglang_pic"] = eval_sglang_mode(
            "sglang_pic", args.base_model, prepared_items, config, args.output_dir,
            store_dir=store_dir, peft_dir=None, context_length=args.context_length, ttft_samples=min(args.ttft_samples, len(rows)),
        )
        register_layouts_for_mode(prepared_items, store_dir, use_attuner_preamble=True)
        results["sglang_pic_attuner_merged"] = eval_sglang_mode(
            "sglang_pic_attuner_merged", merged_dir, prepared_items, config, args.output_dir,
            store_dir=store_dir, peft_dir=None, context_length=args.context_length, ttft_samples=min(args.ttft_samples, len(rows)),
        )
        results["sglang_pic_attuner_lora"] = eval_sglang_mode(
            "sglang_pic_attuner_lora", args.base_model, prepared_items, config, args.output_dir,
            store_dir=store_dir, peft_dir=peft_dir, context_length=args.context_length, ttft_samples=min(args.ttft_samples, len(rows)),
        )

        full_p50 = results["sglang_full"]["ttft_p50_ms"]
        for v in results.values():
            v["ttft_speedup_vs_full"] = round(full_p50 / v["ttft_p50_ms"], 2) if v["ttft_p50_ms"] > 0 else None

        m_preds = [json.loads(l)["raw_output"] for l in (args.output_dir / "sglang_pic_attuner_merged/predictions.jsonl").read_text().splitlines() if l.strip()]
        l_preds = [json.loads(l)["raw_output"] for l in (args.output_dir / "sglang_pic_attuner_lora/predictions.jsonl").read_text().splitlines() if l.strip()]
        exact_match_rate = sum(a == b for a, b in zip(m_preds, l_preds)) / max(1, len(m_preds))

        summary = {
            "merged_vs_peft_exact_output_match": round(exact_match_rate, 4),
            "store_stats": store_stats,
            "results": results,
        }
        write_json(args.output_dir / "sglang_pic_attuner_benchmark.json", summary)
        print("\n=== FINAL SGLANG PIC + ATTUNER BENCHMARK SUMMARY ===", flush=True)
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)

    if args.run_e2e_scaling:
        scaling = run_sglang_scaling_benchmark(
            args.base_model,
            merged_dir,
            peft_dir,
            args.dev_jsonl,
            args.work_dir / "scale_kv_store",
            reuse_existing_store=args.reuse_store,
        )
        write_json(args.output_dir / "sglang_e2e_scaling.json", scaling)
        print("\n=== FINAL SGLANG TTFT / TPOT / E2E SCALING ===", flush=True)
        print(json.dumps(scaling, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
