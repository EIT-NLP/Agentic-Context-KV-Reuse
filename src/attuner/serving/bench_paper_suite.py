"""Sharded, resumable multi-dataset paper benchmark runner for vLLM and SGLang.

Evaluates PIC + Attuner (``full``, ``pic``, ``pic_attuner_merged``, optional
``pic_attuner_lora``) across official Attuner paper test sets using the exact
same position-independent ``ArtifactKVStore`` across both engines.

Subcommands:
  - ``build-store``: Populate a shard's offline base-model artifact KV + preamble/gap KV.
  - ``run-vllm``: Run greedy generation for one (dataset, shard, mode) on vLLM V1.
  - ``run-sglang``: Run greedy generation for one (dataset, shard, mode) on SGLang 1.0.
  - ``evaluate``: Merge shard predictions, write ``run_manifest.json``, and run official evaluator.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import torch
import yaml

from attuner.evaluate import check_bigcode_environment, evaluate
from attuner.io import read_jsonl, write_json
from attuner.plan import build_plan
from attuner.serving.kv_store import ArtifactKVStore, CachedSpan, content_hash
from attuner.serving.sglang_pic_adapter import SGLangPICConfig, sglang_pic_env


def _slice_shard(rows: list[dict], shard_idx: int, num_shards: int) -> list[dict]:
    if num_shards <= 1:
        return rows
    if shard_idx < 0 or shard_idx >= num_shards:
        raise ValueError(f"Invalid shard_idx={shard_idx} for num_shards={num_shards}")
    n = len(rows)
    start = (n * shard_idx) // num_shards
    end = (n * (shard_idx + 1)) // num_shards
    return rows[start:end]


def _build_prepared_items(rows: list[dict], tokenizer: Any) -> tuple[list[dict], dict, dict, dict]:
    plans = [build_plan(tokenizer, row, enable_thinking=False) for row in rows]
    unique_artifacts: dict[str, list[int]] = {}
    unique_preambles: dict[str, list[int]] = {}
    unique_gaps: dict[str, list[int]] = {}
    prepared: list[dict] = []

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

        prepared.append({
            "row": row,
            "token_ids": tokens,
            "prefix_end": cursor,
            "spans_base": spans_base,
            "spans_att": spans_att,
            "artifact_tokens": sum(s.token_count for s in segs),
        })
    return prepared, unique_artifacts, unique_preambles, unique_gaps


def _destroy_vllm(llm: Any) -> None:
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


def _shutdown_sglang(eng: Any) -> None:
    try:
        eng.shutdown()
    except Exception:
        pass
    del eng
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _auto_sglang_mem_fraction() -> float:
    if not torch.cuda.is_available():
        return 0.72
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if total_gb >= 70:
        return 0.82
    if total_gb >= 35:
        return 0.78
    return 0.70


def cmd_build_store(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig

    marker = args.store_dir / "STORE_READY.json"
    if marker.is_file() and not args.overwrite:
        print(f"[suite] Store already ready: {marker}", flush=True)
        return

    if args.store_dir.exists() and args.overwrite:
        shutil.rmtree(args.store_dir)
    args.store_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(str(args.base_model), local_files_only=True)
    all_rows = read_jsonl(args.jsonl)
    rows = _slice_shard(all_rows, args.shard_idx, args.num_shards)
    prepared, uniq_arts, uniq_pres, uniq_gaps = _build_prepared_items(rows, tokenizer)

    max_art_len = max((len(t) for t in uniq_arts.values()), default=256)
    save_max_len = max(args.max_model_len, max_art_len + 64)
    # Keep max_num_batched_tokens >= max_art_len so every single artifact saves in 1 unchunked step
    save_max_batched = max(save_max_len, 8192)

    print(
        f"[suite][build-store] {args.dataset} shard {args.shard_idx}/{args.num_shards}: "
        f"rows={len(rows)}, uniq_artifacts={len(uniq_arts)}, max_art_tok={max_art_len}, "
        f"uniq_pre={len(uniq_pres)//2}, uniq_gaps={len(uniq_gaps)//2}",
        flush=True,
    )

    t0 = time.perf_counter()
    kv_save_base = KVTransferConfig(
        kv_connector="AttunerPICConnector",
        kv_connector_module_path="attuner.serving.vllm_pic_connector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "attuner_kv_store_dir": str(args.store_dir),
            "attuner_pic_mode": "save",
            "attuner_save_namespace": "artifact_base",
            "attuner_pin_memory": False,
            "attuner_preload_ram": False,
            "attuner_max_memory_gb": 0.5,
        },
    )
    llm_base = LLM(
        model=str(args.base_model),
        dtype="bfloat16",
        max_model_len=save_max_len,
        max_num_batched_tokens=save_max_batched,
        max_num_seqs=16,
        gpu_memory_utilization=0.80,
        enable_prefix_caching=False,
        enforce_eager=True,
        kv_transfer_config=kv_save_base,
    )
    save_sp = SamplingParams(temperature=0.0, max_tokens=1)
    art_list = list(uniq_arts.values())
    # Group artifacts so each batch total tokens <= save_max_batched (no chunked prefill!)
    batch_buf: list[dict] = []
    batch_toks = 0
    for toks in art_list:
        if batch_buf and (batch_toks + len(toks) > save_max_batched or len(batch_buf) >= 8):
            llm_base.generate(batch_buf, save_sp, use_tqdm=False)
            batch_buf, batch_toks = [], 0
        batch_buf.append({"prompt_token_ids": toks})
        batch_toks += len(toks)
    if batch_buf:
        llm_base.generate(batch_buf, save_sp, use_tqdm=False)

    for ns, pool in (
        ("preamble_base", {k: v for k, v in uniq_pres.items() if k == content_hash(v, "preamble_base")}),
        ("gap_base", {k: v for k, v in uniq_gaps.items() if k == content_hash(v, "gap_base")}),
    ):
        if pool:
            sp_ns = SamplingParams(
                temperature=0.0, max_tokens=1,
                extra_args={"attuner_save_chunk": True, "attuner_save_namespace": ns},
            )
            for t in pool.values():
                llm_base.generate([{"prompt_token_ids": t}], sp_ns, use_tqdm=False)
    _destroy_vllm(llm_base)
    base_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    kv_save_att = KVTransferConfig(
        kv_connector="AttunerPICConnector",
        kv_connector_module_path="attuner.serving.vllm_pic_connector",
        kv_role="kv_both",
        kv_connector_extra_config={
            "attuner_kv_store_dir": str(args.store_dir),
            "attuner_pic_mode": "save",
            "attuner_save_namespace": "preamble_attuner",
            "attuner_pin_memory": False,
            "attuner_preload_ram": False,
            "attuner_max_memory_gb": 0.5,
        },
    )
    llm_att = LLM(
        model=str(args.merged_model),
        dtype="bfloat16",
        max_model_len=4096,
        max_num_seqs=8,
        gpu_memory_utilization=0.75,
        enable_prefix_caching=False,
        enforce_eager=True,
        kv_transfer_config=kv_save_att,
    )
    for ns, pool in (
        ("preamble_attuner", {k: v for k, v in uniq_pres.items() if k == content_hash(v, "preamble_attuner")}),
        ("gap_attuner", {k: v for k, v in uniq_gaps.items() if k == content_hash(v, "gap_attuner")}),
    ):
        if pool:
            sp_ns = SamplingParams(
                temperature=0.0, max_tokens=1,
                extra_args={"attuner_save_chunk": True, "attuner_save_namespace": ns},
            )
            for t in pool.values():
                llm_att.generate([{"prompt_token_ids": t}], sp_ns, use_tqdm=False)
    _destroy_vllm(llm_att)
    att_s = time.perf_counter() - t1

    disk_gb = sum(p.stat().st_size for p in args.store_dir.glob("kv_*.pt")) / (1024 ** 3)
    stats = {
        "dataset": args.dataset,
        "shard_idx": args.shard_idx,
        "num_shards": args.num_shards,
        "rows": len(rows),
        "unique_artifacts": len(uniq_arts),
        "unique_preambles": len(uniq_pres) // 2,
        "unique_gaps": len(uniq_gaps) // 2,
        "max_prompt_tokens": max(len(it["token_ids"]) for it in prepared),
        "disk_gb": round(disk_gb, 2),
        "base_build_seconds": round(base_s, 1),
        "attuner_preamble_seconds": round(att_s, 1),
    }
    write_json(marker, stats)
    print(f"[suite][build-store] READY: {json.dumps(stats)}", flush=True)


def _register_mode_layouts(prepared: list[dict], store_dir: Path, use_attuner_preamble: bool) -> None:
    store = ArtifactKVStore(store_dir, pin_memory=False)
    for it in prepared:
        spans = it["spans_att"] if use_attuner_preamble else it["spans_base"]
        store.register_layout(it["token_ids"], spans, it["prefix_end"])


def _already_done(out_jsonl: Path, expected_rows: int) -> bool:
    if not out_jsonl.is_file():
        return False
    cnt = sum(1 for l in out_jsonl.open() if l.strip())
    return cnt == expected_rows


def cmd_run_vllm(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig
    from vllm.lora.request import LoRARequest

    all_rows = read_jsonl(args.jsonl)
    rows = _slice_shard(all_rows, args.shard_idx, args.num_shards)
    if _already_done(args.out_jsonl, len(rows)) and not args.overwrite:
        print(f"[suite][vllm] Already complete ({len(rows)} rows): {args.out_jsonl}", flush=True)
        return

    tokenizer = AutoTokenizer.from_pretrained(str(args.base_model), local_files_only=True)
    prepared, _, _, _ = _build_prepared_items(rows, tokenizer)
    max_prompt = max(len(it["token_ids"]) for it in prepared)
    max_model_len = max(args.max_model_len, max_prompt + args.max_new_tokens + 32)
    max_model_len = min(max_model_len, 32768)

    use_pic = args.mode != "full"
    use_attuner_pre = args.mode in ("pic_attuner_merged", "pic_attuner_lora")
    if use_pic:
        _register_mode_layouts(prepared, args.store_dir, use_attuner_pre)

    model_path = args.merged_model if args.mode == "pic_attuner_merged" else args.base_model
    enable_l1 = (not args.disable_vllm_l1_prefix) if use_pic else bool(args.full_enable_prefix_cache)
    llm_kwargs: dict[str, Any] = dict(
        model=str(model_path),
        dtype="bfloat16",
        max_model_len=max_model_len,
        block_size=16,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_caching=enable_l1,
        enforce_eager=False,
    )
    if use_pic:
        llm_kwargs["kv_transfer_config"] = KVTransferConfig(
            kv_connector="AttunerPICConnector",
            kv_connector_module_path="attuner.serving.vllm_pic_connector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "attuner_kv_store_dir": str(args.store_dir),
                "attuner_pic_mode": "load",
                "attuner_pin_memory": True,
                "attuner_preload_ram": True,
                "attuner_max_memory_gb": args.max_memory_gb,
            },
        )
    lora_req = None
    if args.mode == "pic_attuner_lora":
        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = 16
        lora_req = LoRARequest("attuner", 1, str(args.peft_dir))

    print(
        f"[suite][vllm] {args.dataset} shard={args.shard_idx}/{args.num_shards} mode={args.mode} "
        f"rows={len(rows)} max_len={max_model_len} max_new={args.max_new_tokens} bs={args.batch_size}",
        flush=True,
    )
    llm = LLM(**llm_kwargs)
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)

    t0 = time.perf_counter()
    preds: list[dict] = []
    step = len(prepared) if args.batch_size <= 0 else args.batch_size
    for i in range(0, len(prepared), step):
        chunk = prepared[i:i + step]
        outs = llm.generate(
            [{"prompt_token_ids": it["token_ids"]} for it in chunk],
            sp,
            lora_request=lora_req,
            use_tqdm=False,
        )
        for it, o in zip(chunk, outs):
            out0 = o.outputs[0]
            preds.append({
                "instance_id": it["row"]["instance_id"],
                "dataset": args.dataset,
                "method": f"vllm_{args.mode}",
                "raw_output": out0.text,
                "finish_reason": out0.finish_reason,
                "prompt_tokens": len(it["token_ids"]),
                "output_tokens": len(out0.token_ids),
            })
    elapsed = time.perf_counter() - t0
    _destroy_vllm(llm)

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_jsonl.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in preds:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(args.out_jsonl)

    meta = {
        "engine": "vllm",
        "dataset": args.dataset,
        "shard_idx": args.shard_idx,
        "mode": args.mode,
        "rows": len(preds),
        "gen_seconds": round(elapsed, 2),
        "total_prompt_tokens": sum(r["prompt_tokens"] for r in preds),
        "total_output_tokens": sum(r["output_tokens"] for r in preds),
    }
    write_json(args.out_jsonl.with_suffix(".meta.json"), meta)
    print(f"[suite][vllm] DONE: {json.dumps(meta)}", flush=True)


def cmd_run_sglang(args: argparse.Namespace) -> None:
    import sglang as sgl
    from transformers import AutoTokenizer

    all_rows = read_jsonl(args.jsonl)
    rows = _slice_shard(all_rows, args.shard_idx, args.num_shards)
    if _already_done(args.out_jsonl, len(rows)) and not args.overwrite:
        print(f"[suite][sglang] Already complete ({len(rows)} rows): {args.out_jsonl}", flush=True)
        return

    tokenizer = AutoTokenizer.from_pretrained(str(args.base_model), local_files_only=True)
    prepared, _, _, _ = _build_prepared_items(rows, tokenizer)
    max_prompt = max(len(it["token_ids"]) for it in prepared)
    ctx_len = max(args.max_model_len, max_prompt + args.max_new_tokens + 32)
    ctx_len = min(ctx_len, 32768)

    use_pic = args.mode != "full"
    use_attuner_pre = args.mode in ("pic_attuner_merged", "pic_attuner_lora")
    if use_pic:
        _register_mode_layouts(prepared, args.store_dir, use_attuner_pre)

    model_path = args.merged_model if args.mode == "pic_attuner_merged" else args.base_model
    mem_frac = args.mem_fraction_static if args.mem_fraction_static is not None else _auto_sglang_mem_fraction()
    eng_kwargs: dict[str, Any] = dict(
        model_path=str(model_path),
        dtype="bfloat16",
        context_length=ctx_len,
        mem_fraction_static=mem_frac,
        page_size=1,
        log_level="warning",
    )
    if not use_pic and not args.full_enable_prefix_cache:
        eng_kwargs["disable_radix_cache"] = True

    lora_path_arg: str | None = None
    if args.mode == "pic_attuner_lora":
        eng_kwargs["enable_lora"] = True
        eng_kwargs["max_lora_rank"] = 16
        eng_kwargs["max_loras_per_batch"] = 2
        eng_kwargs["lora_paths"] = {"attuner": str(args.peft_dir)}
        lora_path_arg = "attuner"

    print(
        f"[suite][sglang] {args.dataset} shard={args.shard_idx}/{args.num_shards} mode={args.mode} "
        f"rows={len(rows)} ctx={ctx_len} max_new={args.max_new_tokens} bs={args.batch_size} mem={mem_frac}",
        flush=True,
    )

    if use_pic:
        cfg = SGLangPICConfig(
            kv_store_dir=str(args.store_dir),
            mode="load",
            pin_memory=True,
            preload_ram=True,
            max_memory_gb=args.max_memory_gb,
        )
        with sglang_pic_env(cfg):
            eng = sgl.Engine(**eng_kwargs)
    else:
        eng = sgl.Engine(**eng_kwargs)

    sp = {"temperature": 0.0, "max_new_tokens": args.max_new_tokens}
    t0 = time.perf_counter()
    preds: list[dict] = []
    step = len(prepared) if args.batch_size <= 0 else args.batch_size
    for i in range(0, len(prepared), step):
        chunk = prepared[i:i + step]
        kw: dict[str, Any] = {
            "input_ids": [it["token_ids"] for it in chunk],
            "sampling_params": sp,
        }
        if lora_path_arg is not None:
            kw["lora_path"] = [lora_path_arg] * len(chunk)
        outs = eng.generate(**kw)
        for it, out in zip(chunk, outs):
            meta = out.get("meta_info") or {}
            finish = meta.get("finish_reason")
            finish_str = str(finish.get("type", finish)) if isinstance(finish, dict) else str(finish or "")
            preds.append({
                "instance_id": it["row"]["instance_id"],
                "dataset": args.dataset,
                "method": f"sglang_{args.mode}",
                "raw_output": str(out.get("text", "")),
                "finish_reason": finish_str,
                "prompt_tokens": len(it["token_ids"]),
                "output_tokens": int(meta.get("completion_tokens", 0)),
                "cached_tokens": int(meta.get("cached_tokens", 0)),
            })
    elapsed = time.perf_counter() - t0
    _shutdown_sglang(eng)

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out_jsonl.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in preds:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(args.out_jsonl)

    meta = {
        "engine": "sglang",
        "dataset": args.dataset,
        "shard_idx": args.shard_idx,
        "mode": args.mode,
        "rows": len(preds),
        "gen_seconds": round(elapsed, 2),
        "total_prompt_tokens": sum(r["prompt_tokens"] for r in preds),
        "total_output_tokens": sum(r["output_tokens"] for r in preds),
        "total_cached_tokens": sum(r["cached_tokens"] for r in preds),
    }
    write_json(args.out_jsonl.with_suffix(".meta.json"), meta)
    print(f"[suite][sglang] DONE: {json.dumps(meta)}", flush=True)


def cmd_evaluate(args: argparse.Namespace) -> None:
    config = yaml.safe_load(args.config.read_text())
    config["eval_workers"] = args.eval_workers
    all_rows = read_jsonl(args.jsonl)

    mode_dir: Path = args.mode_dir
    mode_dir.mkdir(parents=True, exist_ok=True)

    # Merge shards in order
    merged_preds: list[dict] = []
    gen_seconds = 0.0
    total_out_toks = 0
    for s_idx in range(args.num_shards):
        sp = mode_dir / f"shard_{s_idx}.jsonl"
        if not sp.is_file():
            raise FileNotFoundError(f"Missing shard predictions: {sp}")
        merged_preds.extend(read_jsonl(sp))
        mp = sp.with_suffix(".meta.json")
        if mp.is_file():
            m = json.loads(mp.read_text())
            gen_seconds += float(m.get("gen_seconds", 0.0))
            total_out_toks += int(m.get("total_output_tokens", 0))

    if len(merged_preds) != len(all_rows):
        raise ValueError(f"Merged predictions count {len(merged_preds)} != dataset count {len(all_rows)}")

    pred_path = mode_dir / "predictions.jsonl"
    with pred_path.open("w", encoding="utf-8") as f:
        for r in merged_preds:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Write run_manifest.json (required by evaluate.py for bigcodebench environment identity check)
    manifest = {
        "dataset": args.dataset,
        "engine": args.engine,
        "mode": args.mode,
        "count": len(merged_preds),
        "identity": {
            "request": {
                "evaluation_environment": (
                    check_bigcode_environment(config) if args.dataset == "bigcodebench" else None
                )
            }
        },
    }
    write_json(mode_dir / "run_manifest.json", manifest)

    t0 = time.perf_counter()
    eval_res = evaluate(config, args.dataset, mode_dir, all_rows)
    eval_s = time.perf_counter() - t0

    summary = {
        "dataset": args.dataset,
        "engine": args.engine,
        "mode": args.mode,
        "n": len(all_rows),
        "metrics": eval_res.get("metrics", {}),
        "gen_seconds": round(gen_seconds, 2),
        "eval_seconds": round(eval_s, 1),
        "total_output_tokens": total_out_toks,
        "avg_output_tokens": round(total_out_toks / max(1, len(all_rows)), 1),
    }
    write_json(mode_dir / "summary.json", summary)
    print(f"[suite][eval] {args.dataset} {args.engine}_{args.mode}: {json.dumps(summary, ensure_ascii=False)}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_b = sub.add_parser("build-store")
    p_b.add_argument("--dataset", required=True)
    p_b.add_argument("--jsonl", type=Path, required=True)
    p_b.add_argument("--shard-idx", type=int, default=0)
    p_b.add_argument("--num-shards", type=int, default=1)
    p_b.add_argument("--store-dir", type=Path, required=True)
    p_b.add_argument("--base-model", type=Path, required=True)
    p_b.add_argument("--merged-model", type=Path, required=True)
    p_b.add_argument("--max-model-len", type=int, default=8192)
    p_b.add_argument("--overwrite", action="store_true")

    for eng in ("run-vllm", "run-sglang"):
        p = sub.add_parser(eng)
        p.add_argument("--dataset", required=True)
        p.add_argument("--jsonl", type=Path, required=True)
        p.add_argument("--shard-idx", type=int, default=0)
        p.add_argument("--num-shards", type=int, default=1)
        p.add_argument("--mode", choices=["full", "pic", "pic_attuner_merged", "pic_attuner_lora"], required=True)
        p.add_argument("--store-dir", type=Path, required=True)
        p.add_argument("--base-model", type=Path, required=True)
        p.add_argument("--merged-model", type=Path, required=True)
        p.add_argument("--peft-dir", type=Path, default=None)
        p.add_argument("--out-jsonl", type=Path, required=True)
        p.add_argument("--max-model-len", type=int, default=8192)
        p.add_argument("--max-new-tokens", type=int, default=4096)
        p.add_argument("--batch-size", type=int, default=32)
        p.add_argument("--max-memory-gb", type=float, default=20.0)
        p.add_argument("--overwrite", action="store_true")
        p.add_argument(
            "--full-enable-prefix-cache",
            action="store_true",
            help="Also enable L1 prefix/radix caching in --mode full (default False for full-recompute baseline)",
        )
        if eng == "run-vllm":
            p.add_argument("--gpu-memory-utilization", type=float, default=0.80)
            p.add_argument("--disable-vllm-l1-prefix", action="store_true")
        else:
            p.add_argument("--mem-fraction-static", type=float, default=None)

    p_e = sub.add_parser("evaluate")
    p_e.add_argument("--dataset", required=True)
    p_e.add_argument("--engine", required=True)
    p_e.add_argument("--mode", required=True)
    p_e.add_argument("--config", type=Path, required=True)
    p_e.add_argument("--jsonl", type=Path, required=True)
    p_e.add_argument("--mode-dir", type=Path, required=True)
    p_e.add_argument("--num-shards", type=int, default=1)
    p_e.add_argument("--eval-workers", type=int, default=8)

    args = parser.parse_args(argv)
    if args.cmd == "build-store":
        cmd_build_store(args)
    elif args.cmd == "run-vllm":
        cmd_run_vllm(args)
    elif args.cmd == "run-sglang":
        cmd_run_sglang(args)
    elif args.cmd == "evaluate":
        cmd_evaluate(args)


if __name__ == "__main__":
    main()
