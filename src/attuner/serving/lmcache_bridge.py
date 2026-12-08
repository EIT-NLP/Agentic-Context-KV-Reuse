"""Stock vLLM + LMCache deployment helpers for PIC + Attuner.

Supports both serving topologies out of the box:
1. ``merged``: Offline base-model cache pre-population + online ``vllm serve``
   loading the merged Attuner HF checkpoint (0% LoRA overhead).
2. ``peft_lora``: Single-engine ``vllm serve --enable-lora`` loading the base
   model plus exported PEFT LoRA adapter; cold chunk caching omits the LoRA
   request, while online queries pass ``model="attuner"`` (or ``LoRARequest``).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LMCacheDeploymentSpec:
    """Configuration bundle for launching vLLM + LMCache with Attuner."""

    base_model: str
    mode: str = "merged"  # "merged" | "peft_lora"
    merged_model: str | None = None
    peft_adapter: str | None = None
    lora_name: str = "attuner"
    max_lora_rank: int = 8
    lmcache_host: str = "127.0.0.1"
    lmcache_port: int = 6555
    chunk_size: int = 64
    cpu_buffer_gb: float = 20.0
    engine_type: str = "blend"  # "blend" for non-prefix PIC/CacheBlend, "default" for prefix
    vllm_host: str = "0.0.0.0"
    vllm_port: int = 8000
    max_model_len: int = 8192
    gpu_memory_utilization: float = 0.85
    tensor_parallel_size: int = 1
    kv_backend: str = "attuner_pic"  # "attuner_pic" | "lmcache_mp"
    attuner_kv_store_dir: str = "/tmp/attuner_pic_kv_store"
    enable_prefix_caching: bool = True
    max_memory_gb: float | None = None


def build_lmcache_mp_kv_transfer_config(spec: LMCacheDeploymentSpec) -> dict[str, Any]:
    """Build vLLM ``--kv-transfer-config`` JSON for LMCacheMPConnector or AttunerPICConnector."""
    if spec.kv_backend == "lmcache_mp":
        return {
            "kv_connector": "LMCacheMPConnector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": {
                "lmcache.mp.host": spec.lmcache_host,
                "lmcache.mp.port": spec.lmcache_port,
                "lmcache.mp.chunk_size": spec.chunk_size,
            },
        }
    if spec.kv_backend == "attuner_pic":
        extra: dict[str, Any] = {
            "attuner_kv_store_dir": spec.attuner_kv_store_dir,
            "attuner_pic_mode": "both" if spec.mode == "peft_lora" else "load",
            "attuner_pin_memory": True,
            "attuner_preload_ram": True,
        }
        if spec.max_memory_gb is not None:
            extra["attuner_max_memory_gb"] = spec.max_memory_gb
        return {
            "kv_connector": "AttunerPICConnector",
            "kv_connector_module_path": "attuner.serving.vllm_pic_connector",
            "kv_role": "kv_both",
            "kv_connector_extra_config": extra,
        }
    raise ValueError(f"Unsupported kv_backend: {spec.kv_backend}")


def build_lmcache_server_command(spec: LMCacheDeploymentSpec) -> list[str]:
    """Build the ``lmcache server`` command for LMCache 0.5.x multiprocess blend mode."""
    return [
        "lmcache",
        "server",
        "--host",
        spec.lmcache_host,
        "--port",
        str(spec.lmcache_port),
        "--chunk-size",
        str(spec.chunk_size),
        "--engine-type",
        spec.engine_type,
        "--l1-size-gb",
        str(spec.cpu_buffer_gb),
    ]


def build_vllm_serve_command(spec: LMCacheDeploymentSpec) -> list[str]:
    """Build the ``vllm serve`` CLI command for Merged or Single-Engine PEFT LoRA deployment."""
    if spec.kv_backend == "attuner_pic" and spec.tensor_parallel_size != 1:
        raise NotImplementedError(
            f"AttunerPICConnector currently supports tensor_parallel_size=1 only (got {spec.tensor_parallel_size})"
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

    kv_cfg = build_lmcache_mp_kv_transfer_config(spec)
    cmd = [
        "vllm",
        "serve",
        served_model,
        "--host",
        spec.vllm_host,
        "--port",
        str(spec.vllm_port),
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(spec.max_model_len),
        "--gpu-memory-utilization",
        str(spec.gpu_memory_utilization),
        "--tensor-parallel-size",
        str(spec.tensor_parallel_size),
        "--kv-transfer-config",
        json.dumps(kv_cfg),
    ]
    if not spec.enable_prefix_caching or spec.kv_backend == "lmcache_mp":
        cmd.append("--no-enable-prefix-caching")
    if spec.mode == "peft_lora":
        cmd.extend([
            "--enable-lora",
            "--max-lora-rank",
            str(spec.max_lora_rank),
            "--lora-modules",
            f"{spec.lora_name}={spec.peft_adapter}",
        ])
    return cmd


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Print ready-to-run vLLM + LMCache + Attuner commands.")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--merged-model")
    parser.add_argument("--peft-adapter")
    parser.add_argument("--mode", choices=["merged", "peft_lora"], default="merged")
    parser.add_argument("--kv-backend", choices=["attuner_pic", "lmcache_mp"], default="attuner_pic")
    parser.add_argument("--kv-store-dir", default="/tmp/attuner_pic_kv_store")
    parser.add_argument("--chunk-size", type=int, default=64)
    parser.add_argument("--max-model-len", type=int, default=8192)
    args = parser.parse_args(argv)

    spec = LMCacheDeploymentSpec(
        base_model=args.base_model,
        mode=args.mode,
        merged_model=args.merged_model,
        peft_adapter=args.peft_adapter,
        chunk_size=args.chunk_size,
        max_model_len=args.max_model_len,
        kv_backend=args.kv_backend,
        attuner_kv_store_dir=args.kv_store_dir,
    )
    out = {
        "mode": spec.mode,
        "kv_backend": spec.kv_backend,
        "kv_transfer_config": build_lmcache_mp_kv_transfer_config(spec),
        "vllm_serve_command": build_vllm_serve_command(spec),
    }
    if spec.kv_backend == "lmcache_mp":
        out["lmcache_server_command"] = build_lmcache_server_command(spec)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
