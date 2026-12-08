"""Fused multi-layer Triton kernels for zero-overhead PIC KV cache scatter.

Replaces 36-layer Python loops (36–72 PyTorch ``index_put_`` / ``index_copy_``
launches per span) with a **single** fused Triton kernel across all transformer
layers and KV heads for both:
  1. vLLM >=0.34 4D unified ``b_h_n_2d`` layout: ``[num_blocks, H_kv, block_size, 2*D]``
  2. SGLang ``MHATokenToKVPool`` split K/V buffers: ``k_buf[l], v_buf[l]`` ``[max_slots, H_kv, D]``

Automatically falls back to PyTorch when Triton or CUDA is unavailable.
"""
from __future__ import annotations

from typing import Sequence

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only hosts without triton
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    HAS_TRITON = False


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


if HAS_TRITON:

    @triton.jit
    def _scatter_vllm_b_h_n_2d_kernel(
        src_ptr,
        layer_ptrs_ptr,
        block_idx_ptr,
        block_off_ptr,
        src_sl: tl.int64,
        src_st: tl.int64,
        src_sh: tl.int64,
        dst_sb: tl.int64,
        dst_sh: tl.int64,
        dst_sn: tl.int64,
        H_kv: tl.constexpr,
        D2: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D2: tl.constexpr,
    ):
        pid_t = tl.program_id(0).to(tl.int64)
        pid_l = tl.program_id(1).to(tl.int64)

        b = tl.load(block_idx_ptr + pid_t).to(tl.int64)
        o = tl.load(block_off_ptr + pid_t).to(tl.int64)
        dst_base = tl.load(layer_ptrs_ptr + pid_l).to(src_ptr.dtype)

        offs_h = tl.arange(0, BLOCK_H)[:, None]
        offs_d = tl.arange(0, BLOCK_D2)[None, :]
        mask = (offs_h < H_kv) & (offs_d < D2)

        src_offs = pid_l * src_sl + pid_t * src_st + offs_h.to(tl.int64) * src_sh + offs_d.to(tl.int64)
        vals = tl.load(src_ptr + src_offs, mask=mask)

        dst_offs = b * dst_sb + o * dst_sn + offs_h.to(tl.int64) * dst_sh + offs_d.to(tl.int64)
        tl.store(dst_base + dst_offs, vals, mask=mask)

    @triton.jit
    def _scatter_sglang_split_kv_kernel(
        src_ptr,
        k_ptrs_ptr,
        v_ptrs_ptr,
        kv_indices_ptr,
        src_sl: tl.int64,
        src_skv: tl.int64,
        src_st: tl.int64,
        src_sh: tl.int64,
        dst_st: tl.int64,
        dst_sh: tl.int64,
        H_kv: tl.constexpr,
        D: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_t = tl.program_id(0).to(tl.int64)
        pid_l = tl.program_id(1).to(tl.int64)

        slot = tl.load(kv_indices_ptr + pid_t).to(tl.int64)
        k_base = tl.load(k_ptrs_ptr + pid_l).to(src_ptr.dtype)
        v_base = tl.load(v_ptrs_ptr + pid_l).to(src_ptr.dtype)

        offs_h = tl.arange(0, BLOCK_H)[:, None]
        offs_d = tl.arange(0, BLOCK_D)[None, :]
        mask = (offs_h < H_kv) & (offs_d < D)

        base_src = pid_l * src_sl + pid_t * src_st + offs_h.to(tl.int64) * src_sh + offs_d.to(tl.int64)
        k_vals = tl.load(src_ptr + base_src, mask=mask)
        v_vals = tl.load(src_ptr + base_src + src_skv, mask=mask)

        dst_offs = slot * dst_st + offs_h.to(tl.int64) * dst_sh + offs_d.to(tl.int64)
        tl.store(k_base + dst_offs, k_vals, mask=mask)
        tl.store(v_base + dst_offs, v_vals, mask=mask)


class VLLMScatterPlan:
    """Cached GPU pointer table & strides for zero-overhead batched Triton scatter into vLLM."""

    def __init__(self, kv_caches_by_layer: Sequence[torch.Tensor]) -> None:
        if not kv_caches_by_layer:
            raise ValueError("Empty kv_caches_by_layer")
        first = kv_caches_by_layer[0]
        self.num_layers = len(kv_caches_by_layer)
        self.device = first.device
        self.dtype = first.dtype
        self._layer_sig = tuple(
            (int(c.data_ptr()), tuple(c.shape), tuple(c.stride()), c.dtype, c.device)
            for c in kv_caches_by_layer
        )
        self.can_use_triton = (
            HAS_TRITON
            and first.is_cuda
            and first.ndim == 4
            and first.stride(-1) == 1
            and all(
                c.ndim == 4
                and c.shape == first.shape
                and c.stride() == first.stride()
                and c.dtype == first.dtype
                and c.device == first.device
                for c in kv_caches_by_layer
            )
        )
        if self.can_use_triton:
            self.layer_ptrs = torch.tensor(
                [int(c.data_ptr()) for c in kv_caches_by_layer],
                dtype=torch.int64,
                device=self.device,
            )
            self.dst_sb, self.dst_sh, self.dst_sn, _ = first.stride()
            self.h_kv = int(first.shape[1])
            self.d2 = int(first.shape[3])
            self.block_h = _next_pow2(self.h_kv)
            self.block_d2 = _next_pow2(self.d2)
        else:
            self.layer_ptrs = None

    def matches(self, kv_caches_by_layer: Sequence[torch.Tensor]) -> bool:
        if not self.can_use_triton or len(kv_caches_by_layer) != self.num_layers:
            return False
        for c, sig in zip(kv_caches_by_layer, self._layer_sig):
            if (int(c.data_ptr()), tuple(c.shape), tuple(c.stride()), c.dtype, c.device) != sig:
                return False
        return True

    def scatter(
        self,
        gpu_packed: torch.Tensor,
        block_idx: torch.Tensor,
        block_off: torch.Tensor,
        *,
        token_first: bool = False,
    ) -> None:
        """Scatter ``gpu_packed`` into all ``L`` vLLM caches in 1 fused Triton kernel.

        Supports both token-first ``[T, L, H_kv, 2*D]`` (zero-copy pinned-slice DMA layout)
        and layer-first ``[L, T, H_kv, 2*D]``.
        """
        if not self.can_use_triton or self.layer_ptrs is None:
            raise RuntimeError("VLLMScatterPlan cannot use Triton for this layout/device")
        if gpu_packed.device != self.device or gpu_packed.dtype != self.dtype:
            raise ValueError(
                f"Device/dtype mismatch: src=({gpu_packed.device}, {gpu_packed.dtype}) "
                f"vs plan=({self.device}, {self.dtype})"
            )
        if token_first:
            num_tokens, num_layers, h_kv, d2 = gpu_packed.shape
        else:
            num_layers, num_tokens, h_kv, d2 = gpu_packed.shape
        if num_tokens <= 0:
            return
        if num_layers != self.num_layers or h_kv != self.h_kv or d2 != self.d2:
            raise ValueError(
                f"Shape mismatch: src={tuple(gpu_packed.shape)} (token_first={token_first}) "
                f"vs plan=({self.num_layers}, T, {self.h_kv}, {self.d2})"
            )
        if block_idx.ndim != 1 or block_off.ndim != 1:
            raise ValueError(f"Expected 1D index tensors, got {block_idx.ndim}D and {block_off.ndim}D")
        if block_idx.dtype not in (torch.int32, torch.int64) or block_off.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"Expected int32/int64 index tensors, got {block_idx.dtype} and {block_off.dtype}")
        if block_idx.shape[0] < num_tokens or block_off.shape[0] < num_tokens:
            raise ValueError(
                f"Index length mismatch: num_tokens={num_tokens}, "
                f"len(block_idx)={block_idx.shape[0]}, len(block_off)={block_off.shape[0]}"
            )
        if block_idx.device != self.device or block_off.device != self.device:
            raise ValueError(
                f"Index device mismatch: block_idx={block_idx.device}, block_off={block_off.device}, plan={self.device}"
            )
        if not block_idx.is_contiguous():
            block_idx = block_idx.contiguous()
        if not block_off.is_contiguous():
            block_off = block_off.contiguous()
        if gpu_packed.stride(-1) != 1:
            gpu_packed = gpu_packed.contiguous()
        if token_first:
            src_st, src_sl, src_sh, _ = gpu_packed.stride()
        else:
            src_sl, src_st, src_sh, _ = gpu_packed.stride()
        grid = (num_tokens, num_layers)
        _scatter_vllm_b_h_n_2d_kernel[grid](
            gpu_packed,
            self.layer_ptrs,
            block_idx,
            block_off,
            src_sl,
            src_st,
            src_sh,
            self.dst_sb,
            self.dst_sh,
            self.dst_sn,
            H_kv=self.h_kv,
            D2=self.d2,
            BLOCK_H=self.block_h,
            BLOCK_D2=self.block_d2,
            num_warps=4,
        )


class SGLangScatterPlan:
    """Cached GPU pointer tables & strides for zero-overhead batched Triton scatter into SGLang."""

    def __init__(
        self,
        k_buffers: Sequence[torch.Tensor],
        v_buffers: Sequence[torch.Tensor],
    ) -> None:
        if len(k_buffers) != len(v_buffers) or not k_buffers:
            raise ValueError("Mismatched or empty SGLang k_buffers / v_buffers")
        k_views = [b if b.ndim == 3 else b.view(-1, b.shape[-2], b.shape[-1]) for b in k_buffers]
        v_views = [b if b.ndim == 3 else b.view(-1, b.shape[-2], b.shape[-1]) for b in v_buffers]
        first_k = k_views[0]
        self.num_layers = len(k_views)
        self.device = first_k.device
        self.dtype = first_k.dtype
        self._k_sig = tuple(
            (int(k.data_ptr()), tuple(k.shape), tuple(k.stride()), k.dtype, k.device)
            for k in k_views
        )
        self._v_sig = tuple(
            (int(v.data_ptr()), tuple(v.shape), tuple(v.stride()), v.dtype, v.device)
            for v in v_views
        )
        self.can_use_triton = (
            HAS_TRITON
            and first_k.is_cuda
            and first_k.stride(-1) == 1
            and all(
                k.shape == first_k.shape
                and k.stride() == first_k.stride()
                and k.dtype == first_k.dtype
                and k.device == first_k.device
                and v.shape == first_k.shape
                and v.stride() == first_k.stride()
                and v.dtype == first_k.dtype
                and v.device == first_k.device
                for k, v in zip(k_views, v_views)
            )
        )
        if self.can_use_triton:
            self.k_ptrs = torch.tensor(
                [int(k.data_ptr()) for k in k_views],
                dtype=torch.int64,
                device=self.device,
            )
            self.v_ptrs = torch.tensor(
                [int(v.data_ptr()) for v in v_views],
                dtype=torch.int64,
                device=self.device,
            )
            self.dst_st, self.dst_sh, _ = first_k.stride()
            self.h_kv = int(first_k.shape[1])
            self.d = int(first_k.shape[2])
            self.block_h = _next_pow2(self.h_kv)
            self.block_d = _next_pow2(self.d)
        else:
            self.k_ptrs = None
            self.v_ptrs = None

    def matches(self, k_buffers: Sequence[torch.Tensor], v_buffers: Sequence[torch.Tensor]) -> bool:
        if not self.can_use_triton or len(k_buffers) != self.num_layers or len(v_buffers) != self.num_layers:
            return False
        for k_raw, v_raw, k_sig, v_sig in zip(k_buffers, v_buffers, self._k_sig, self._v_sig):
            try:
                k = k_raw if k_raw.ndim == 3 else k_raw.view(-1, k_raw.shape[-2], k_raw.shape[-1])
                v = v_raw if v_raw.ndim == 3 else v_raw.view(-1, v_raw.shape[-2], v_raw.shape[-1])
            except RuntimeError:
                return False
            if (int(k.data_ptr()), tuple(k.shape), tuple(k.stride()), k.dtype, k.device) != k_sig:
                return False
            if (int(v.data_ptr()), tuple(v.shape), tuple(v.stride()), v.dtype, v.device) != v_sig:
                return False
        return True

    def scatter(self, gpu_kv: torch.Tensor, kv_indices: torch.Tensor) -> None:
        """Scatter ``gpu_kv`` ``[L, 2, T, H_kv, D]`` into all ``L`` SGLang K/V pools in 1 kernel."""
        if not self.can_use_triton or self.k_ptrs is None or self.v_ptrs is None:
            raise RuntimeError("SGLangScatterPlan cannot use Triton for this layout/device")
        if gpu_kv.device != self.device or gpu_kv.dtype != self.dtype:
            raise ValueError(
                f"Device/dtype mismatch: src=({gpu_kv.device}, {gpu_kv.dtype}) "
                f"vs plan=({self.device}, {self.dtype})"
            )
        num_layers, two, num_tokens, h_kv, d = gpu_kv.shape
        if num_tokens <= 0:
            return
        if two != 2 or num_layers != self.num_layers or h_kv != self.h_kv or d != self.d:
            raise ValueError(
                f"Shape mismatch: src={tuple(gpu_kv.shape)} vs plan=({self.num_layers}, 2, T, {self.h_kv}, {self.d})"
            )
        if kv_indices.ndim != 1:
            raise ValueError(f"Expected 1D kv_indices, got {kv_indices.ndim}D")
        if kv_indices.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"Expected int32/int64 kv_indices, got {kv_indices.dtype}")
        if kv_indices.shape[0] < num_tokens:
            raise ValueError(f"kv_indices length {kv_indices.shape[0]} < num_tokens {num_tokens}")
        if kv_indices.device != self.device:
            raise ValueError(f"kv_indices device {kv_indices.device} != plan device {self.device}")
        if not kv_indices.is_contiguous():
            kv_indices = kv_indices.contiguous()
        if gpu_kv.stride(-1) != 1:
            gpu_kv = gpu_kv.contiguous()
        src_sl, src_skv, src_st, src_sh, _ = gpu_kv.stride()
        grid = (num_tokens, num_layers)
        _scatter_sglang_split_kv_kernel[grid](
            gpu_kv,
            self.k_ptrs,
            self.v_ptrs,
            kv_indices,
            src_sl,
            src_skv,
            src_st,
            src_sh,
            self.dst_st,
            self.dst_sh,
            H_kv=self.h_kv,
            D=self.d,
            BLOCK_H=self.block_h,
            BLOCK_D=self.block_d,
            num_warps=4,
        )
