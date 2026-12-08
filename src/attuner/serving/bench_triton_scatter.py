"""Microbenchmark: PyTorch 36-layer Python scatter loop vs Fused 1-kernel Triton scatter.

Measures exact GPU kernel time and full Pinned-H2D + Scatter time for Qwen3-4B dimensions
(L=36, H_kv=8, D=128, bfloat16) across both vLLM (>=0.34 b_h_n_2d) and SGLang (split K/V).
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from attuner.serving.triton_kv_kernels import HAS_TRITON, SGLangScatterPlan, VLLMScatterPlan


def _bench_cuda_ms(fn, warmup: int = 5, iters: int = 25) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times: list[float] = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(float(start.elapsed_time(end)))
    return {
        "median_ms": round(statistics.median(times), 4),
        "mean_ms": round(statistics.mean(times), 4),
        "min_ms": round(min(times), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=36)
    ap.add_argument("--kv-heads", type=int, default=8)
    ap.add_argument("--head-dim", type=int, default=128)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--lengths", type=str, default="512,2048,4096,8192")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    assert torch.cuda.is_available(), "CUDA required"
    assert HAS_TRITON, "Triton required"

    L, H, D, B = args.layers, args.kv_heads, args.head_dim, args.block_size
    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    max_t = max(lengths)
    num_blocks = (max_t // B) + 64
    max_slots = max_t + 1024

    vllm_caches = [
        torch.zeros(num_blocks, H, B, 2 * D, dtype=torch.bfloat16, device="cuda")
        for _ in range(L)
    ]
    vllm_plan = VLLMScatterPlan(vllm_caches)
    assert vllm_plan.can_use_triton

    sg_k = [torch.zeros(max_slots, H, D, dtype=torch.bfloat16, device="cuda") for _ in range(L)]
    sg_v = [torch.zeros(max_slots, H, D, dtype=torch.bfloat16, device="cuda") for _ in range(L)]
    sg_plan = SGLangScatterPlan(sg_k, sg_v)
    assert sg_plan.can_use_triton

    report = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "dims": {"L": L, "H_kv": H, "D": D, "block_size": B, "dtype": "bfloat16"},
        "results": [],
    }

    for T in lengths:
        kv_bytes_mb = (L * 2 * T * H * D * 2) / (1024 ** 2)
        n_blk = T // B
        perm_blocks = torch.randperm(num_blocks, device="cuda")[:n_blk]
        tok_pos = torch.arange(T, dtype=torch.long, device="cuda")
        b_idx = perm_blocks[tok_pos // B]
        b_off = tok_pos % B

        # vLLM: token-first [T, L, H, 2*D] pinned CPU & GPU
        src_v_gpu = torch.randn(T, L, H, 2 * D, dtype=torch.bfloat16, device="cuda")
        src_v_cpu = src_v_gpu.cpu().pin_memory()
        src_v_lf_gpu = src_v_gpu.permute(1, 0, 2, 3).contiguous()  # [L, T, H, 2*D]

        # Parity check
        vllm_ref = [torch.zeros_like(c) for c in vllm_caches]
        for l_i, lc in enumerate(vllm_ref):
            lc[b_idx, :, b_off, :] = src_v_lf_gpu[l_i]
        for lc in vllm_caches:
            lc.zero_()
        vllm_plan.scatter(src_v_gpu, b_idx, b_off, token_first=True)
        torch.cuda.synchronize()
        vllm_bitwise = all(torch.equal(a, b) for a, b in zip(vllm_caches, vllm_ref))
        assert vllm_bitwise, f"vLLM bitwise mismatch at T={T}"
        del vllm_ref

        def vllm_old_scatter():
            for l_i, lc in enumerate(vllm_caches):
                lc[b_idx, :, b_off, :] = src_v_lf_gpu[l_i]

        def vllm_new_scatter():
            vllm_plan.scatter(src_v_gpu, b_idx, b_off, token_first=True)

        def vllm_old_e2e():
            g = src_v_cpu.to("cuda", non_blocking=True)
            for l_i, lc in enumerate(vllm_caches):
                lc[b_idx, :, b_off, :] = g[:, l_i]

        def vllm_new_e2e():
            g = src_v_cpu.to("cuda", non_blocking=True)
            vllm_plan.scatter(g, b_idx, b_off, token_first=True)

        v_old_k = _bench_cuda_ms(vllm_old_scatter)
        v_new_k = _bench_cuda_ms(vllm_new_scatter)
        v_old_e = _bench_cuda_ms(vllm_old_e2e)
        v_new_e = _bench_cuda_ms(vllm_new_e2e)

        # SGLang: split [L, 2, T, H, D]
        sg_idx = torch.randperm(max_slots, dtype=torch.long, device="cuda")[:T]
        src_s_gpu = torch.randn(L, 2, T, H, D, dtype=torch.bfloat16, device="cuda")
        src_s_cpu = src_s_gpu.cpu().pin_memory()

        sg_k_ref = [torch.zeros_like(t) for t in sg_k]
        sg_v_ref = [torch.zeros_like(t) for t in sg_v]
        for l_i in range(L):
            sg_k_ref[l_i].index_copy_(0, sg_idx, src_s_gpu[l_i, 0])
            sg_v_ref[l_i].index_copy_(0, sg_idx, src_s_gpu[l_i, 1])
        for t in sg_k + sg_v:
            t.zero_()
        sg_plan.scatter(src_s_gpu, sg_idx)
        torch.cuda.synchronize()
        sg_bitwise = all(torch.equal(a, b) for a, b in zip(sg_k + sg_v, sg_k_ref + sg_v_ref))
        assert sg_bitwise, f"SGLang bitwise mismatch at T={T}"
        del sg_k_ref, sg_v_ref

        def sg_old_scatter():
            for l_i in range(L):
                sg_k[l_i].index_copy_(0, sg_idx, src_s_gpu[l_i, 0])
                sg_v[l_i].index_copy_(0, sg_idx, src_s_gpu[l_i, 1])

        def sg_new_scatter():
            sg_plan.scatter(src_s_gpu, sg_idx)

        def sg_old_e2e():
            g = src_s_cpu.to("cuda", non_blocking=True)
            for l_i in range(L):
                sg_k[l_i].index_copy_(0, sg_idx, g[l_i, 0])
                sg_v[l_i].index_copy_(0, sg_idx, g[l_i, 1])

        def sg_new_e2e():
            g = src_s_cpu.to("cuda", non_blocking=True)
            sg_plan.scatter(g, sg_idx)

        s_old_k = _bench_cuda_ms(sg_old_scatter)
        s_new_k = _bench_cuda_ms(sg_new_scatter)
        s_old_e = _bench_cuda_ms(sg_old_e2e)
        s_new_e = _bench_cuda_ms(sg_new_e2e)

        row = {
            "tokens": T,
            "kv_mb": round(kv_bytes_mb, 1),
            "vllm_bitwise_equal": vllm_bitwise,
            "sglang_bitwise_equal": sg_bitwise,
            "vllm_scatter_only_old_ms": v_old_k["median_ms"],
            "vllm_scatter_only_triton_ms": v_new_k["median_ms"],
            "vllm_scatter_speedup": round(v_old_k["median_ms"] / max(v_new_k["median_ms"], 1e-6), 2),
            "vllm_h2d_plus_scatter_old_ms": v_old_e["median_ms"],
            "vllm_h2d_plus_scatter_triton_ms": v_new_e["median_ms"],
            "vllm_e2e_speedup": round(v_old_e["median_ms"] / max(v_new_e["median_ms"], 1e-6), 2),
            "sglang_scatter_only_old_ms": s_old_k["median_ms"],
            "sglang_scatter_only_triton_ms": s_new_k["median_ms"],
            "sglang_scatter_speedup": round(s_old_k["median_ms"] / max(s_new_k["median_ms"], 1e-6), 2),
            "sglang_h2d_plus_scatter_old_ms": s_old_e["median_ms"],
            "sglang_h2d_plus_scatter_triton_ms": s_new_e["median_ms"],
            "sglang_e2e_speedup": round(s_old_e["median_ms"] / max(s_new_e["median_ms"], 1e-6), 2),
        }
        report["results"].append(row)
        print(json.dumps(row), flush=True)

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2))
        print(f"Saved microbenchmark to {out_p}", flush=True)


if __name__ == "__main__":
    main()
