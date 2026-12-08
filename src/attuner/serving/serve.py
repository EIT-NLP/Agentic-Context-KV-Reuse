"""Unified online serving launcher for PIC + Attuner on vLLM and SGLang.

Examples:
    # Print or launch vLLM OpenAI-compatible server (Merged Attuner, 0% LoRA overhead)
    python -m attuner.serving.serve vllm \
      --base-model /models/Qwen3-4B \
      --merged-model /models/Qwen3-4B-Attuner-Merged \
      --mode merged --kv-store-dir /tmp/attuner_pic_kv_store --exec

    # Print or launch SGLang OpenAI-compatible server (Single-Engine PEFT LoRA)
    python -m attuner.serving.serve sglang \
      --base-model /models/Qwen3-4B \
      --peft-adapter /models/Qwen3-4B-Attuner-PEFT \
      --mode peft_lora --kv-store-dir /tmp/attuner_pic_kv_store --exec
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from .lmcache_bridge import LMCacheDeploymentSpec, build_vllm_serve_command
from .sglang_pic_adapter import (
    SGLangDeploymentSpec,
    SGLangPICConfig,
    build_sglang_pic_env,
    build_sglang_serve_command,
)


def _src_root_env(base_env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if base_env is None else base_env)
    src_root = str(Path(__file__).resolve().parents[2])
    existing = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    if src_root not in existing:
        env["PYTHONPATH"] = os.pathsep.join([src_root, *existing]) if existing else src_root
    return env


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="engine", required=True)

    for eng_name, default_port in (("vllm", 8000), ("sglang", 30000)):
        p = sub.add_parser(eng_name, help=f"Launch or print {eng_name} PIC+Attuner online server")
        p.add_argument("--base-model", required=True)
        p.add_argument("--merged-model", default=None)
        p.add_argument("--peft-adapter", default=None)
        p.add_argument("--mode", choices=["merged", "peft_lora"], default="merged")
        p.add_argument("--lora-name", default="attuner")
        p.add_argument("--max-lora-rank", type=int, default=16)
        p.add_argument("--kv-store-dir", default="/tmp/attuner_pic_kv_store")
        p.add_argument("--host", default="0.0.0.0")
        p.add_argument("--port", type=int, default=default_port)
        p.add_argument("--max-model-len", type=int, default=8192)
        p.add_argument("--gpu-memory-utilization", type=float, default=0.80)
        p.add_argument("--tp-size", type=int, default=1)
        p.add_argument("--max-memory-gb", type=float, default=None, help="Host pinned RAM cap for ArtifactKVStore")
        if eng_name == "vllm":
            p.add_argument("--kv-backend", choices=["attuner_pic", "lmcache_mp"], default="attuner_pic")
            p.add_argument("--disable-prefix-caching", action="store_true", help="Disable vLLM L1 GPU prefix cache")
        else:
            p.add_argument("--page-size", type=int, default=1)
        p.add_argument("--exec", action="store_true", help="Execute the server directly instead of printing JSON")

    args = parser.parse_args(argv)

    if args.engine == "vllm":
        spec = LMCacheDeploymentSpec(
            base_model=args.base_model,
            mode=args.mode,
            merged_model=args.merged_model,
            peft_adapter=args.peft_adapter,
            lora_name=args.lora_name,
            max_lora_rank=args.max_lora_rank,
            vllm_host=args.host,
            vllm_port=args.port,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            tensor_parallel_size=args.tp_size,
            kv_backend=args.kv_backend,
            attuner_kv_store_dir=args.kv_store_dir,
            enable_prefix_caching=not args.disable_prefix_caching,
            max_memory_gb=args.max_memory_gb,
        )
        cmd = build_vllm_serve_command(spec)
        env = _src_root_env()
        extra_env = {"PYTHONPATH": env["PYTHONPATH"]}
    else:
        spec_sg = SGLangDeploymentSpec(
            base_model=args.base_model,
            mode=args.mode,
            merged_model=args.merged_model,
            peft_adapter=args.peft_adapter,
            lora_name=args.lora_name,
            max_lora_rank=args.max_lora_rank,
            kv_store_dir=args.kv_store_dir,
            host=args.host,
            port=args.port,
            context_length=args.max_model_len,
            mem_fraction_static=args.gpu_memory_utilization,
            tp_size=args.tp_size,
            page_size=args.page_size,
            max_memory_gb=args.max_memory_gb,
        )
        cmd, pic_env = build_sglang_serve_command(spec_sg)
        cfg = SGLangPICConfig(
            kv_store_dir=spec_sg.kv_store_dir,
            mode="both" if spec_sg.mode == "peft_lora" else "load",
            pin_memory=True,
            preload_ram=True,
            max_memory_gb=spec_sg.max_memory_gb,
        )
        env = build_sglang_pic_env(cfg)
        extra_env = {**pic_env, "PYTHONPATH": env["PYTHONPATH"]}

    if not args.exec:
        payload = {
            "engine": args.engine,
            "mode": args.mode,
            "env": extra_env,
            "command": cmd,
            "shell": " ".join(f"{k}={shlex.quote(v)}" for k, v in extra_env.items())
            + " "
            + " ".join(shlex.quote(c) for c in cmd),
        }
        print(json.dumps(payload, indent=2))
        return

    proc = subprocess.run(cmd, env=env)
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
