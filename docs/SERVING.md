# Native Serving Guide: vLLM (>=0.34), SGLang (>=1.0) & LMCache

<p><b>English</b> | <a href="SERVING_zh.md">简体中文</a></p>

> For design background, systems profiling, ablations, and future outlook, see our [blog (EN / 简体中文)](https://skycxh.github.io/blog/2026/attuner-vllm-sglang-serving/).

ATTUNER adapts only online query projections (`q_proj` LoRA) while keeping
offline artifact KV caches 100% frozen from the unmodified base model. This
enables **zero-recomputation, zero-fork** integration into both **vLLM V1**
(`AttunerPICConnector`) and **SGLang 1.0+** (`AttunerPICRadixCache`) sharing
the exact same engine-agnostic `ArtifactKVStore`.

## Architecture Highlights

1. **Zero-Fork Dual-Engine Integration**:
   - **vLLM (>=0.34)**: Implements `KVConnectorBase_V1` (`src/attuner/serving/vllm_pic_connector.py`) to inject position-independent artifact KV directly into PagedAttention blocks (`b_h_n_2d`, `kv_first`, `block_first`) with L1 GPU prefix cache synergy (`enable_prefix_caching=True`, skipping `[0, num_computed_tokens)`).
   - **SGLang (>=1.0)**: Hooks `UnifiedRadixCache` / `RadixCache` via `src/attuner/serving/sglang_pic_adapter.py` and `src/attuner/serving/_sglang_bootstrap/sitecustomize.py` (including an automatic GQA-accurate Q-only LoRA compatibility hook for stock SGLang 1.0).
   - **Shared `ArtifactKVStore`**: Offline artifact KV built by either engine is 100% reusable by the other without conversion.
2. **Fused Single-Kernel Triton KV Scatter** (`src/attuner/serving/triton_kv_kernels.py`):
   - Replaces 36-layer (vLLM) / 72-call (SGLang) Python scatter loops with a single fused Triton kernel (`grid=(T, L)`), with automatic PyTorch fallback when Triton or CUDA is unavailable.
3. **Half-RAM Token-First Zero-Copy Pinned DMA** (`src/attuner/serving/kv_store.py`):
   - `pack_mode="packed"` (vLLM) drops the duplicated raw copy (50% host RAM savings) and stores pinned tensors in token-first `[T, L, H_kv, 2*D]` layout so any L1-skip or block-aligned slice `[lo:hi]` remains contiguous and pinned for true async PCIe DMA.
   - `pack_mode="split"` (SGLang) skips whole L1-cached spans (`span.end <= start_token`) to preserve pinned contiguity without mid-span copies.
4. **Two Deployment Modes (Zero Retraining)**:
   - **Merged HF weights (`--mode merged`)**: Offline KV uses unmodified base weights; online serving loads `W_q' = W_q + (alpha/r) B A` with zero online LoRA overhead.
   - **Single-Engine Dynamic PEFT LoRA (`--mode peft_lora`)**: One `--enable-lora` engine populates cold artifact KV with LoRA disabled (`lora_request=None` / `lora_path=None`) and serves online queries with the exported PEFT adapter.

---

## 1. Installation

Use a dedicated virtual environment for the target serving engine so its
PyTorch / Transformers / FlashInfer versions stay isolated from the training
environment pins (`torch==2.8.0`, `transformers==4.57.1` in `pyproject.toml`):

```bash
# vLLM V1 serving environment (Python 3.12 recommended)
pip install "vllm>=0.34.0" "safetensors>=0.4" pyyaml numpy tqdm
pip install --no-deps -e .

# SGLang 1.0 serving environment (Python 3.12 recommended)
pip install "sglang>=1.0.0" "safetensors>=0.4" ninja pyyaml numpy tqdm
pip install --no-deps -e .
```

## 2. Export Serving Weights & Populate Offline KV Store

```bash
# 2a. Export zero-overhead Merged HF weights and/or PEFT LoRA adapter
python -m attuner.export \
  --adapter checkpoints/Qwen3-4B/attuner/adapter \
  --base-model models/Qwen3-4B \
  --merged-out models/Qwen3-4B-Attuner-Merged \
  --peft-out models/Qwen3-4B-Attuner-PEFT \
  --overwrite

# 2b. Populate offline base-model artifact KV store (reusable across vLLM and SGLang)
python -m attuner.serving.bench_paper_suite build-store \
  --dataset musique \
  --jsonl data/prepared/musique/test.jsonl \
  --store-dir /tmp/attuner_pic_kv_store \
  --base-model models/Qwen3-4B \
  --merged-model models/Qwen3-4B-Attuner-Merged
```

For custom online applications, register each prompt's span layout before
sending the request using `ArtifactKVStore(store_dir).register_layout(token_ids, spans, prefix_end)`
(see `bench_paper_suite.py:_register_mode_layouts` for a minimal example). If a
server starts in `load` mode against an empty `store_dir`, it logs a warning and
falls back to standard full prefill until entries and layouts are present.

### Zero-Fork Serving Scope & Boundaries

- **Single-GPU per worker (`tp_size=1`)**: Both `AttunerPICConnector` and `AttunerPICRadixCache` currently enforce `tp_size=1` and validate store geometry (`store_meta.json`: layers, KV heads, head dim, dtype) on startup.
- **Contiguous prefix alignment**: Stock vLLM V1 injects external KV in multiples of `block_size` (typically `16`), recomputing up to `block_size - 1` tail tokens online; SGLang with `page_size=1` injects exact token boundaries.
- **Inter-artifact separator gaps**: To inject a single contiguous prefix `[0, prefix_end)` into stock vLLM/SGLang without multi-turn scheduler splits, short inter-artifact separator tokens (typically 1–4 tokens on multi-artifact datasets) are cached independently like artifacts, whereas `attuner.runtime` encodes inter-artifact gaps online.
- **Benchmark L1 baseline**: In the 6-dataset throughput table, `Full` disables L1 prefix caching (`enable_prefix_caching=False` / `disable_radix_cache=True`) to measure against the paper's full-recompute baseline, while `PIC+ATTUNER` enables L1+L2 synergy. Pass `--full-enable-prefix-cache` to `bench_paper_suite.py` for same-L1 comparison, or inspect the A100 BigCodeBench ablation below separating pure L2 (`260.7 s`) from L1+L2 (`160.5 s`).

## 3. Launch Native vLLM V1 (`AttunerPICConnector`)

```bash
# Merged mode (zero LoRA overhead; add --exec to launch directly)
python -m attuner.serving.serve vllm \
  --base-model models/Qwen3-4B \
  --merged-model models/Qwen3-4B-Attuner-Merged \
  --mode merged \
  --kv-backend attuner_pic \
  --kv-store-dir /tmp/attuner_pic_kv_store \
  --max-memory-gb 32

# Single-engine dynamic PEFT LoRA mode
python -m attuner.serving.serve vllm \
  --base-model models/Qwen3-4B \
  --peft-adapter models/Qwen3-4B-Attuner-PEFT \
  --mode peft_lora \
  --kv-backend attuner_pic \
  --kv-store-dir /tmp/attuner_pic_kv_store \
  --max-memory-gb 32
```

## 4. Launch Native SGLang 1.0 (`AttunerPICRadixCache`)

```bash
# Merged mode (add --exec to launch directly)
python -m attuner.serving.serve sglang \
  --base-model models/Qwen3-4B \
  --merged-model models/Qwen3-4B-Attuner-Merged \
  --mode merged \
  --kv-store-dir /tmp/attuner_pic_kv_store \
  --max-memory-gb 32

# Single-engine dynamic PEFT LoRA mode
python -m attuner.serving.serve sglang \
  --base-model models/Qwen3-4B \
  --peft-adapter models/Qwen3-4B-Attuner-PEFT \
  --mode peft_lora \
  --kv-store-dir /tmp/attuner_pic_kv_store \
  --max-memory-gb 32
```

## 5. Optional: Stock vLLM + LMCache 0.5.x (`LMCacheMPConnector`)

```bash
python -m attuner.serving.lmcache_bridge \
  --base-model models/Qwen3-4B \
  --merged-model models/Qwen3-4B-Attuner-Merged \
  --mode merged \
  --kv-backend lmcache_mp \
  --chunk-size 64
```

---

## 6. Verification & Efficiency Benchmarks

```bash
# 1. Unit tests (export math, paged/radix roundtrip, vLLM/SGLang lifecycles, Triton parity & RAM cap)
PYTHONPATH=src python -m unittest discover -s tests -p "test_*.py" -v

# 2. Fused Triton scatter microbenchmark (Qwen3-4B: L=36, H_kv=8, D=128)
PYTHONPATH=src python -m attuner.serving.bench_triton_scatter \
  --layers 36 --kv-heads 8 --head-dim 128 --block-size 16 \
  --lengths 512,2048,4096,8192

# 3. Single-request 512-8K TTFT / TPOT / E2E scaling
PYTHONPATH=src python -m attuner.serving.bench_vllm_pic \
  --base-model models/Qwen3-4B \
  --adapter checkpoints/Qwen3-4B/attuner/adapter \
  --config configs/qwen3_4b.yaml \
  --dev-jsonl data/prepared/musique/test.jsonl \
  --output-dir results/serving/vllm \
  --limit 200 --ttft-samples 100 --max-model-len 8192 --run-e2e-scaling

PYTHONPATH=src python -m attuner.serving.bench_sglang_pic \
  --base-model models/Qwen3-4B \
  --adapter checkpoints/Qwen3-4B/attuner/adapter \
  --config configs/qwen3_4b.yaml \
  --dev-jsonl data/prepared/musique/test.jsonl \
  --output-dir results/serving/sglang \
  --limit 200 --ttft-samples 100 --context-length 8192 --run-e2e-scaling
```

---

## 7. Detailed Efficiency Benchmarks (`Qwen3-4B`, `L16–33` Adapter)

### Triton Fused Scatter Microbenchmark (NVIDIA A100-SXM4-40GB, `L=36, H_kv=8, D=128, bf16`)

All lengths verified **100% bitwise identical** (`torch.equal`) to PyTorch reference:

| Tokens (KV Size) | vLLM Loop | **vLLM Triton** | vLLM Speedup | SGLang Loop | **SGLang Triton** | SGLang Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `512` (`72 MB`) | `0.770 ms` | **`0.150 ms`** | **`5.15×`** | `1.141 ms` | **`0.148 ms`** | **`7.73×`** |
| `2048` (`288 MB`) | `1.697 ms` | **`0.487 ms`** | **`3.48×`** | `1.195 ms` | **`0.480 ms`** | **`2.49×`** |
| `4096` (`576 MB`) | `3.204 ms` | **`0.945 ms`** | **`3.39×`** | `1.967 ms` | **`0.920 ms`** | **`2.14×`** |
| `8192` (`1152 MB`) | `6.155 ms` | **`1.835 ms`** | **`3.35×`** | `3.659 ms` | **`1.787 ms`** | **`2.05×`** (`~1.29 TB/s`) |

### A100-40GB Continuous-Batching Optimization Ablation (`bs=0`, `max_memory_gb=32.0`)

| Dataset / Shard | Configuration | Wall Time | Speedup vs. Old PIC | Speedup vs. A100 Full |
|---|---|---:|---:|---:|
| **BigCodeBench** (`n=667`) | vLLM Full (baseline) | `326.7 s` | — | `1.00×` |
| **BigCodeBench** (`n=667`) | vLLM PIC+ATTUNER (old: 36-layer loop, L1 off) | `350.0 s` | `1.00×` | `0.93×` |
| **BigCodeBench** (`n=667`) | vLLM + Triton + Half-RAM Token-first (L1 off) | **`260.7 s`** | **`1.34×`** | **`1.25×`** |
| **BigCodeBench** (`n=667`) | **vLLM + Triton + Half-RAM Token-first + L1 on** | **`160.5 s`** | **`2.18×`** | **`2.04×`** |
| **MuSiQue Shard 0** (`n=805`, `28.1 GB`) | **vLLM / SGLang optimized (100% RAM-resident)** | **`13.81 s` / `25.05 s`** | **`~10.6×` / `~2.41×`** | **`~1.86×` / `~1.10×`** |

### Full 6-Dataset Continuous-Batching Throughput (NVIDIA L4 24GB, `n = 5,914`, `bs=0`, 100% RAM-Resident)

| Dataset (`n`) | `vLLM Full` | **`vLLM PIC+ATTUNER`** | **vLLM Speedup** | `SGLang Full` | **`SGLang PIC+ATTUNER`** | **SGLang Speedup** |
|---|---:|---:|---:|---:|---:|---:|
| **BigCodeBench** (`667`) | `1723.4 s` | **`825.9 s`** | **`2.09×`** | `1858.9 s` | **`776.9 s`** | **`2.39×`** |
| **LogicBench** (`760`) | `1044.0 s` | **`521.6 s`** | **`2.00×`** | `1164.8 s` | **`524.0 s`** | **`2.22×`** |
| **MuSiQue** (`2,417`) | `341.1 s` | **`172.7 s`** | **`1.98×`** | `351.0 s` | **`226.2 s`** | **`1.55×`** |
| **CHAMP** (`223`) | `822.0 s` | **`568.0 s`** | **`1.45×`** | `755.0 s` | **`574.1 s`** | **`1.32×`** |
| **MedCalc-Bench** (`1,100`) | `1267.5 s` | **`881.4 s`** | **`1.44×`** | `1447.3 s` | **`968.1 s`** | **`1.49×`** |
| **TheoremQA** (`747`) | `754.5 s` | **`601.2 s`** | **`1.25×`** | `751.2 s` | **`701.6 s`** | **`1.07×`** |
| **Total (`5,914` examples)** | **`5952.5 s`** | **`3570.8 s`** | **`1.67×`** | **`6328.1 s`** | **`3770.9 s`** | **`1.68×`** |
