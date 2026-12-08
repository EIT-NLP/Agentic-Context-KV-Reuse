"""Export trained Attuner LoRA adapters to serving-ready formats.

Supports two zero-retraining deployment formats for accelerated inference engines
(vLLM, LMCache, SGLang, HuggingFace):

1. ``merged``: Merges ``W' = W + (alpha / rank) * (B @ A)`` directly into the
   base HF safetensors weights for zero online LoRA overhead. Offline artifact
   KV cache construction continues to use the unmodified base model.
2. ``peft``: Converts Attuner's ``adapter.pt`` into a standard PEFT / vLLM LoRA
   directory (``adapter_model.safetensors`` + ``adapter_config.json``) for
   single-engine dynamic LoRA serving (LoRA disabled when populating cold
   artifact caches; LoRA enabled for online prefill & decode).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def _assert_disjoint_output(output_dir: Path, *input_dirs: Path) -> None:
    """Reject output paths that equal, contain, or reside inside any input directory."""
    for src in input_dirs:
        if output_dir == src or output_dir.is_relative_to(src) or src.is_relative_to(output_dir):
            raise ValueError(
                f"Output directory {output_dir} overlaps with input directory {src}; "
                "choose a distinct destination directory."
            )


def _publish_staged_dir(staging_dir: Path, output_dir: Path, *, overwrite: bool) -> None:
    if output_dir.exists():
        if not overwrite:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise FileExistsError(f"Output directory already exists: {output_dir} (pass --overwrite)")
        backup_dir = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.old_", dir=output_dir.parent))
        backup_dir.rmdir()
        output_dir.rename(backup_dir)
        try:
            staging_dir.rename(output_dir)
        except Exception:
            backup_dir.rename(output_dir)
            raise
        shutil.rmtree(backup_dir, ignore_errors=True)
    else:
        staging_dir.rename(output_dir)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_attuner_adapter(adapter_dir: Path) -> tuple[dict, dict[str, tuple[torch.Tensor, torch.Tensor]]]:
    adapter_dir = Path(adapter_dir)
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    raw = torch.load(adapter_dir / "adapter.pt", map_location="cpu", weights_only=True)

    target_spec = str(cfg.get("target", "q_proj"))
    targets = tuple(v.strip() for v in target_spec.replace("+", ",").split(",") if v.strip())
    layer_start = int(cfg["layer_start"])
    layer_end = int(cfg["layer_end"])

    pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for layer_idx in range(layer_start, layer_end + 1):
        for proj in targets:
            a_key = f"{layer_idx}.{proj}.lora_a"
            b_key = f"{layer_idx}.{proj}.lora_b"
            if a_key not in raw and len(targets) == 1:
                a_key = f"{layer_idx}.lora_a"
                b_key = f"{layer_idx}.lora_b"
            if a_key not in raw or b_key not in raw:
                raise KeyError(f"Missing LoRA tensors for layer {layer_idx} {proj} in {adapter_dir / 'adapter.pt'}")
            parent = "mlp" if proj == "down_proj" else "self_attn"
            hf_weight_name = f"model.layers.{layer_idx}.{parent}.{proj}.weight"
            pairs[hf_weight_name] = (raw[a_key].detach().cpu(), raw[b_key].detach().cpu())
    return cfg, pairs


def export_merged_model(base_model_dir: Path, adapter_dir: Path, output_dir: Path, *, overwrite: bool = False) -> dict:
    """Merge Attuner LoRA deltas into base HF safetensors shards on CPU."""
    base_model_dir = Path(base_model_dir).resolve()
    adapter_dir = Path(adapter_dir).resolve()
    output_dir = Path(output_dir).resolve()

    _assert_disjoint_output(output_dir, base_model_dir, adapter_dir)
    if output_dir.exists() and not overwrite:
        raise FileExistsError(f"Output directory already exists: {output_dir} (pass --overwrite)")

    cfg, pairs = _load_attuner_adapter(adapter_dir)
    rank = int(cfg["rank"])
    alpha = float(cfg["alpha"])
    scale = alpha / rank

    index_path = base_model_dir / "model.safetensors.index.json"
    single_path = base_model_dir / "model.safetensors"

    if index_path.is_file():
        index_data = json.loads(index_path.read_text())
        weight_map: dict[str, str] = index_data["weight_map"]
        shard_to_targets: dict[str, list[str]] = {}
        for weight_name in pairs:
            if weight_name not in weight_map:
                raise KeyError(f"Adapter target weight {weight_name} not found in {index_path}")
            shard_to_targets.setdefault(weight_map[weight_name], []).append(weight_name)
        all_shards = sorted(set(weight_map.values()))
    elif single_path.is_file():
        all_shards = ["model.safetensors"]
        shard_to_targets = {"model.safetensors": list(pairs.keys())}
    else:
        raise FileNotFoundError(f"No safetensors weights found in {base_model_dir}")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.tmp_", dir=output_dir.parent))
    try:
        # Copy all non-shard config/tokenizer files
        shard_set = set(all_shards)
        for item in sorted(base_model_dir.iterdir()):
            if item.name.startswith(".") or item.name in shard_set or not item.is_file():
                continue
            shutil.copy2(item, staging_dir / item.name)

        merged_stats = {}
        for shard_name in all_shards:
            src_shard = base_model_dir / shard_name
            dst_shard = staging_dir / shard_name
            target_weights = shard_to_targets.get(shard_name, [])
            if not target_weights:
                shutil.copy2(src_shard, dst_shard)
                continue
            tensors = load_file(str(src_shard), device="cpu")
            for weight_name in target_weights:
                base_w = tensors[weight_name]
                lora_a, lora_b = pairs[weight_name]
                delta = (lora_b.float() @ lora_a.float()) * scale
                merged = (base_w.float() + delta).to(base_w.dtype)
                tensors[weight_name] = merged
                merged_stats[weight_name] = {
                    "shape": list(base_w.shape),
                    "dtype": str(base_w.dtype).removeprefix("torch."),
                    "delta_frobenius_norm": float(delta.norm().item()),
                    "delta_max_abs": float(delta.abs().max().item()),
                    "base_frobenius_norm": float(base_w.float().norm().item()),
                }
            save_file(tensors, str(dst_shard), metadata={"format": "pt"})

        manifest = {
            "format": "attuner_merged_hf_v1",
            "base_model": str(base_model_dir),
            "source_adapter": str(adapter_dir),
            "source_adapter_sha256": _sha256(adapter_dir / "adapter.pt"),
            "adapter_config": cfg,
            "merged_weights_count": len(merged_stats),
            "merged_weights": merged_stats,
            "serving_note": (
                "Use the unmodified base model for offline artifact KV cache construction, "
                "and this merged model for zero-overhead online PIC+Attuner prefill and decoding."
            ),
        }
        (staging_dir / "attuner_merge_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        _publish_staged_dir(staging_dir, output_dir, overwrite=overwrite)
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    return manifest


def export_peft_lora(adapter_dir: Path, output_dir: Path, *, base_model_name_or_path: str | None = None, overwrite: bool = False) -> dict:
    """Convert Attuner adapter.pt into a standard PEFT / vLLM LoRA directory."""
    adapter_dir = Path(adapter_dir).resolve()
    output_dir = Path(output_dir).resolve()

    disjoint_inputs = [adapter_dir]
    if base_model_name_or_path:
        base_candidate = Path(base_model_name_or_path)
        if base_candidate.exists():
            disjoint_inputs.append(base_candidate.resolve())
    _assert_disjoint_output(output_dir, *disjoint_inputs)
    if output_dir.exists() and not overwrite:
        raise FileExistsError(f"Output directory already exists: {output_dir} (pass --overwrite)")

    cfg, pairs = _load_attuner_adapter(adapter_dir)
    rank = int(cfg["rank"])
    alpha = float(cfg["alpha"])
    layer_start = int(cfg["layer_start"])
    layer_end = int(cfg["layer_end"])
    target_spec = str(cfg.get("target", "q_proj"))
    targets = [v.strip() for v in target_spec.replace("+", ",").split(",") if v.strip()]

    peft_tensors: dict[str, torch.Tensor] = {}
    for hf_weight_name, (lora_a, lora_b) in pairs.items():
        # hf_weight_name: model.layers.{i}.self_attn.q_proj.weight
        prefix = "base_model.model." + hf_weight_name.removesuffix(".weight")
        peft_tensors[f"{prefix}.lora_A.weight"] = lora_a.contiguous()
        peft_tensors[f"{prefix}.lora_B.weight"] = lora_b.contiguous()

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging_dir = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.tmp_", dir=output_dir.parent))
    try:
        save_file(peft_tensors, str(staging_dir / "adapter_model.safetensors"), metadata={"format": "pt"})

        if base_model_name_or_path is None:
            ident = str(cfg.get("model_identifier") or "")
            base_model_name_or_path = ident.split("|", 1)[0] if "|" in ident else ""

        peft_config = {
            "auto_mapping": None,
            "base_model_name_or_path": base_model_name_or_path,
            "bias": "none",
            "fan_in_fan_out": False,
            "inference_mode": True,
            "init_lora_weights": True,
            "layers_pattern": "layers",
            "layers_to_transform": list(range(layer_start, layer_end + 1)),
            "lora_alpha": int(alpha) if float(alpha).is_integer() else alpha,
            "lora_dropout": 0.0,
            "modules_to_save": None,
            "peft_type": "LORA",
            "r": rank,
            "revision": None,
            "target_modules": targets,
            "task_type": "CAUSAL_LM",
            "use_dora": False,
            "use_rslora": False,
        }
        (staging_dir / "adapter_config.json").write_text(json.dumps(peft_config, indent=2) + "\n")

        manifest = {
            "format": "attuner_peft_lora_v1",
            "source_adapter": str(adapter_dir),
            "source_adapter_sha256": _sha256(adapter_dir / "adapter.pt"),
            "tensor_count": len(peft_tensors),
            "layers": [layer_start, layer_end],
            "target_modules": targets,
            "rank": rank,
            "alpha": alpha,
        }
        (staging_dir / "attuner_peft_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        _publish_staged_dir(staging_dir, output_dir, overwrite=overwrite)
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    return manifest


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True, help="Attuner adapter directory (adapter.pt + adapter_config.json)")
    parser.add_argument("--base-model", type=Path, help="Base HF model directory (required for --merged-out)")
    parser.add_argument("--merged-out", type=Path, help="Destination directory for merged HF model weights")
    parser.add_argument("--peft-out", type=Path, help="Destination directory for standard PEFT / vLLM LoRA")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    if not args.merged_out and not args.peft_out:
        parser.error("Specify at least one of --merged-out or --peft-out")
    if args.merged_out and args.peft_out:
        _assert_disjoint_output(args.merged_out.resolve(), args.peft_out.resolve())
    if args.merged_out:
        if not args.base_model:
            parser.error("--merged-out requires --base-model")
        m = export_merged_model(args.base_model, args.adapter, args.merged_out, overwrite=args.overwrite)
        print(json.dumps({"merged_out": str(args.merged_out), "merged_weights_count": m["merged_weights_count"]}, indent=2))
    if args.peft_out:
        m = export_peft_lora(
            args.adapter,
            args.peft_out,
            base_model_name_or_path=str(args.base_model) if args.base_model else None,
            overwrite=args.overwrite,
        )
        print(json.dumps({"peft_out": str(args.peft_out), "tensor_count": m["tensor_count"], "layers": m["layers"]}, indent=2))


if __name__ == "__main__":
    main()
