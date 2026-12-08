# ATTUNER: Recomputation-Free Agentic Context KV Reuse

<p align="center">
  <a href="https://arxiv.org/abs/2609.36722"><img src="https://img.shields.io/badge/Paper-arXiv-b31b1b?style=flat-square&amp;logo=arxiv&amp;logoColor=white" alt="Paper"></a>
  <a href="https://skycxh.github.io/attuner-project-page/"><img src="https://img.shields.io/badge/Project_Page-Website-0078D4?style=flat-square" alt="Project Page"></a>
  <a href="#native-serving-vllm--sglang"><img src="https://img.shields.io/badge/Serving-vLLM_%26_SGLang-2ea44f?style=flat-square" alt="Native Serving"></a>
  <a href="https://skycxh.github.io/blog/2026/attuner-vllm-sglang-serving/"><img src="https://img.shields.io/badge/Blog-Serving_Deep_Dive-d97706?style=flat-square" alt="Technical Blog"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/Citation-BibTeX-5B4B8A?style=flat-square" alt="Citation"></a>
</p>

<p align="center">
  <b>English</b> | <a href="README_zh.md">简体中文</a>
</p>

<p align="center"><strong>Learn to read a frozen cache, without rewriting it.</strong></p>

Attuner trains small query-projection adapters to read independently cached
artifacts. The base model and stored artifact KV remain unchanged. One adapter
per base model is trained on skills, documents and memory messages together.

This repository provides data preparation, Full/PIC/PIC-Pos evaluation,
teacher-response collection, adapter training, evaluation after training, six
comparison methods, and zero-fork native serving for vLLM and SGLang. **Model
weights and teacher responses are not included.** Historical experiment
launchers and visualization code are not included.

![Comparison of inference-time correction, cache-side training, and ATTUNER query-side adaptation](assets/overview.png)

*ATTUNER adapts online queries while keeping independently constructed artifact KV unchanged.*

### News

- **[2026-12]** Added native serving support for **vLLM (>=0.34)** and **SGLang (>=1.0)** (Merged HF & PEFT LoRA, fused Triton KV scatter; up to **9.5×** 8K TTFT and **1.68×** E2E throughput speedup on L4). See [Native Serving](#native-serving-vllm--sglang), [docs/SERVING.md](docs/SERVING.md), and the [technical blog post](https://skycxh.github.io/blog/2026/attuner-vllm-sglang-serving/).
- **[2026-09]** Initial release of ATTUNER code, reproducibility guide, and paper ([arXiv:2609.36722](https://arxiv.org/abs/2609.36722)).

### Demo

Full, PIC, and ATTUNER on a BigCodeBench task with Qwen3-4B, shown side by side at original speed.

https://github.com/user-attachments/assets/44e28624-a433-4a57-90b7-b9684e0b13bd

---

## Native Serving (vLLM & SGLang)

ATTUNER plugs natively into stock **vLLM (>=0.34, V1 `KVConnectorBase_V1`)** and
stock **SGLang (>=1.0, `UnifiedRadixCache` / `RadixCache`)** with **zero engine
forking** and **0% artifact recomputation**. Both engines share the same
engine-agnostic `ArtifactKVStore` (`src/attuner/serving/`), support both
**Merged HF weights** (zero online LoRA overhead) and **Single-Engine Dynamic
PEFT LoRA**, and combine three systems optimizations:

- **Fused single-kernel Triton KV scatter** (`src/attuner/serving/triton_kv_kernels.py`): replaces 36-layer (vLLM) / 72-call (SGLang) Python loops with one fused Triton kernel (`5.15×–7.73×` scatter speedup on A100-40GB, `~1.29 TB/s` HBM2 at 8K, 100% bitwise equal to PyTorch reference, automatic PyTorch fallback).
- **Half-RAM token-first zero-copy pinned DMA** (`src/attuner/serving/kv_store.py`): stores vLLM packed KV in `[T, L, H_kv, 2*D]` pinned RAM (50% host RAM savings vs dual raw+packed storage; any L1-skip or block-aligned slice stays contiguous and pinned) and preserves pinned DMA on SGLang.
- **L1 GPU prefix cache + L2 PIC synergy**: preserves L1 GPU prefix hits (`enable_prefix_caching=True` on vLLM; `UnifiedRadixCache` on SGLang) and transfers only uncached suffixes from L2 pinned host RAM.

### Quickstart

Use a dedicated serving venv (so vLLM / SGLang PyTorch versions stay isolated
from the training pins `torch==2.8.0` / `transformers==4.57.1`; see
[docs/SERVING.md](docs/SERVING.md)), then export weights, build the offline KV
store, and launch:

```bash
# 1. Export zero-overhead Merged HF weights and/or PEFT LoRA adapter
python -m attuner.export \
  --adapter "$ADAPTER" \
  --base-model "$MODEL" \
  --merged-out models/Qwen3-4B-Attuner-Merged \
  --peft-out models/Qwen3-4B-Attuner-PEFT \
  --overwrite

# 2. Populate offline base-model artifact KV store (reused by both vLLM & SGLang)
python -m attuner.serving.bench_paper_suite build-store \
  --dataset musique \
  --jsonl data/prepared/musique/test.jsonl \
  --store-dir /tmp/attuner_pic_kv_store \
  --base-model "$MODEL" \
  --merged-model models/Qwen3-4B-Attuner-Merged

# 3. Launch stock vLLM V1 with AttunerPICConnector (omit --exec to print command)
python -m attuner.serving.serve vllm \
  --base-model "$MODEL" \
  --merged-model models/Qwen3-4B-Attuner-Merged \
  --mode merged --kv-store-dir /tmp/attuner_pic_kv_store --max-memory-gb 32 --exec

# 4. Launch stock SGLang 1.0 with AttunerPICRadixCache (reuses the exact same KV store)
python -m attuner.serving.serve sglang \
  --base-model "$MODEL" \
  --merged-model models/Qwen3-4B-Attuner-Merged \
  --mode merged --kv-store-dir /tmp/attuner_pic_kv_store --max-memory-gb 32 --exec
```

For Single-Engine PEFT LoRA mode (`--mode peft_lora`), custom prompt layout
registration (`ArtifactKVStore.register_layout`), LMCache bridge commands, and
unit test / microbenchmark commands, see [docs/SERVING.md](docs/SERVING.md).

### Measured serving efficiency (`Qwen3-4B`, Merged)

**Single-request 8K latency (NVIDIA L4 24GB, Warm-L2 pinned RAM / Cold-L1):**

| Engine | Full TTFT | PIC + ATTUNER TTFT | TTFT Speedup | Decode TPOT | E2E (32 tok) |
|---|---:|---:|---:|---:|---:|
| **vLLM 0.34** | `1674.4 ms` | **`176.8 ms`** | **`9.47×`** | `38.0 ms/tok` *(0 overhead)* | **`2.10×`** |
| **SGLang 1.0** | `1631.1 ms` | **`171.9 ms`** | **`9.49×`** *(Warm-L1 `56.2 ms` / **`29.01×`**)* | `37.6 ms/tok` *(0 overhead)* | **`2.08×`** |

**Full 6-dataset continuous-batching E2E throughput (same NVIDIA L4 24GB, `n = 5,914`, `bs=0`, 100% RAM-resident; `Full` = full-recompute baseline with L1 prefix cache off, `PIC+ATTUNER` = L1+L2 synergy):**

| Dataset (`n`) | `vLLM Full` | **`vLLM PIC+ATTUNER`** | **vLLM Speedup** | `SGLang Full` | **`SGLang PIC+ATTUNER`** | **SGLang Speedup** |
|---|---:|---:|---:|---:|---:|---:|
| **BigCodeBench** (`667`) | `1723.4 s` | **`825.9 s`** | **`2.09×`** | `1858.9 s` | **`776.9 s`** | **`2.39×`** |
| **LogicBench** (`760`) | `1044.0 s` | **`521.6 s`** | **`2.00×`** | `1164.8 s` | **`524.0 s`** | **`2.22×`** |
| **MuSiQue** (`2,417`) | `341.1 s` | **`172.7 s`** | **`1.98×`** | `351.0 s` | **`226.2 s`** | **`1.55×`** |
| **CHAMP** (`223`) | `822.0 s` | **`568.0 s`** | **`1.45×`** | `755.0 s` | **`574.1 s`** | **`1.32×`** |
| **MedCalc-Bench** (`1,100`) | `1267.5 s` | **`881.4 s`** | **`1.44×`** | `1447.3 s` | **`968.1 s`** | **`1.49×`** |
| **TheoremQA** (`747`) | `754.5 s` | **`601.2 s`** | **`1.25×`** | `751.2 s` | **`701.6 s`** | **`1.07×`** |
| **Total (`5,914` examples)** | **`5952.5 s`** | **`3570.8 s`** | **`1.67×`** | **`6328.1 s`** | **`3770.9 s`** | **`1.68×`** |

On NVIDIA A100-SXM4-40GB, the same kernel and L1/L2 optimizations accelerate
`vLLM PIC+ATTUNER` on full BigCodeBench (`n = 667`) from `350.0 s` (naive
36-layer Python scatter, L1 off) to **`160.5 s`** (**`2.18×`** vs. unoptimized
PIC; **`2.04×`** vs. A100 `vLLM Full` `326.7 s`), and achieve **`13.81 s`** on
RAM-resident MuSiQue Shard 0 (`n = 805`). See [docs/SERVING.md](docs/SERVING.md)
for full microbenchmarks and ablations.

---

### Paper Reproduction Workflow

1. [Install the environment](#1-install) and [prepare models and datasets](#2-download-base-models-and-prepare-datasets).
2. [Evaluate Full, PIC and PIC-Pos](#3-evaluate-full-pic-and-pic-pos) as references.
3. [Collect teacher responses](#4-collect-full-teacher-responses), [train ATTUNER](#5-train-attuner), and [evaluate the adapter](#6-evaluate-after-training).
4. [Run comparison methods](#7-other-baselines) and [measure efficiency separately](#8-measure-efficiency-separately).

## 1. Install

Use Linux, an NVIDIA GPU, and a CUDA-compatible NVIDIA driver.

After cloning or downloading this repository:

```bash
cd Recomputation-free-KV-Reuse
conda env create -f environment.yml
conda activate attuner
python -m pip install --upgrade pip
python -m pip install torch==2.8.0
python -m pip install -e '.[test]'
python -m pip install -e third_party/SR-Agents
python -m pip install tensorflow-cpu==2.20.0
python -m pip check
```

SR-Agents installs the benchmark scoring dependencies, including BigCodeBench's
test libraries. TensorFlow is installed separately for tasks that import it.
**No Docker image or external setup.sh is required.** BigCodeBench evaluates
generated code in local subprocesses; use a disposable environment without
credentials or important files. Its resource guard is not a security sandbox.

Run all commands below from the repository root with this environment active.
Core runtime versions are PyTorch 2.8.0 and Transformers 4.57.1. The package does
not silently upgrade Transformers to the versions used by older experiment scripts.

## 2. Download base models and prepare datasets

```bash
hf download Qwen/Qwen3-4B --local-dir models/Qwen3-4B
# Optional: repeat the experiments on 8B.
hf download Qwen/Qwen3-8B --local-dir models/Qwen3-8B

python -m attuner.prepare --download
```

Preparation downloads the official SRA-Bench, MuSiQue and PersonaMem-v2 inputs,
applies the included fixed sample/skill partitions, and writes `data/prepared/`.
It does not download teacher responses or trained adapters.

| Dataset | Evaluation examples | Context | Metric |
|---|---:|---|---|
| TheoremQA | 747 | Annotated skill | Accuracy |
| LogicBench | 760 | Annotated skill | Accuracy |
| MedCalc-Bench | 1,100 | Annotated skill | Accuracy |
| CHAMP | 223 | Annotated skills | Accuracy |
| BigCodeBench | 667 | Annotated skills; skill-disjoint test partition | pass@1 |
| MuSiQue | 2,417 | Supporting documents only | EM / F1 |
| PersonaMem-v2 | 5,000 | Relevant annotated messages only | Accuracy |

MuSiQue uses the official answerable **dev split as the evaluation set** because
its hidden test answers are not public. PersonaMem uses the GT-message setting,
not full conversation histories. Standard skill prompts retain their separators.

The shared training mixture contains 4,000 MuSiQue questions, 4,000 PersonaMem
questions and 4,000 synthetic BigCodeBench skill-use questions. The synthetic
questions and skill IDs are included under `data/synthetic/`; they contain no
teacher answers. Training-side BigCodeBench skills are disjoint from evaluation
skills, and PersonaMem training personas are disjoint from evaluation personas.
The exact selections are in `data/splits/`.

If the official MuSiQue Google Drive download is unavailable, follow the
[author download instructions](https://github.com/StonyBrookNLP/musique), put
`musique_ans_v1.0_train.jsonl` at `data/raw/musique/train.jsonl` and
`musique_ans_v1.0_dev.jsonl` at `data/raw/musique/dev.jsonl`, then rerun preparation.
Already downloaded files are reused.

## 3. Evaluate Full, PIC and PIC-Pos

Choose a local model and its configuration:

```bash
export MODEL="$PWD/models/Qwen3-4B"
export CONFIG=configs/qwen3_4b.yaml
export GPU_IDS=0,1
```

For 8B, set `MODEL="$PWD/models/Qwen3-8B"` and
`CONFIG=configs/qwen3_8b.yaml`. Set `GPU_IDS` to the devices you want to use.

```bash
python -m attuner.benchmark \
  --config "$CONFIG" --model "$MODEL" --gpus "$GPU_IDS" \
  --methods full,pic,pic-pos \
  --output "results/quality/$(basename "$MODEL")/reference"
```

By default this evaluates all seven datasets. To select a subset, add
`--datasets champ,bigcodebench,musique,personamem_v2`.
`pic-pos` is the CLI alias for `position_oracle`.

Each GPU generates a different sample shard. CPU scoring of a completed dataset
can run while the next dataset generates answers. Quality generation does not
report TTFT. Logs are under each method/dataset directory as `worker-0.log`, etc.;
`predictions.jsonl` contains answers and `summary.json` contains final metrics.

Rerun the same command to resume. Keep the same GPU count while resuming a
partially generated dataset. If only scoring failed, add `--score-only`; this
does not load a GPU model. Use a new output directory after changing model
weights, data, adapter or inference settings.

## 4. Collect Full teacher responses

No prepared teacher files are distributed. Generate them with the corresponding
base model, using the fixed training questions from step 2:

```bash
python -m attuner.benchmark --collect \
  --config "$CONFIG" --model "$MODEL" --gpus "$GPU_IDS" \
  --output "results/teachers/$(basename "$MODEL")"
```

This uses greedy Full prefill with thinking disabled. It generates up to 256
response tokens for MuSiQue and PersonaMem, and 1,024 for BigCodeBench. Responses
and token IDs are saved under `data/teachers/<model-name>/` for training.
The same command resumes missing examples. Collect separate responses for 4B
and 8B; do not train one model using the other model's responses.

Training recomputes Full teacher distributions on these saved prefixes.
This is distribution KL supervision, not just cross-entropy on sampled answers.

## 5. Train Attuner

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
  -m attuner.train --config "$CONFIG" --model "$MODEL" \
  --output "checkpoints/$(basename "$MODEL")/attuner"
```

Set `--nproc_per_node` to the number of visible GPUs.

Defaults: all layers L0–35, query projections only, rank 8, alpha 16, AdamW,
learning rate 2e-4, one epoch and global batch 16. Micro-batch is 1; gradient
accumulation is computed automatically from the GPU count.
Full teacher and PIC student use the same prompt and response prefix.
Artifact KV is built with adapters disabled. No training-performance diagnostic
is required before starting a run.

The adapter is exported to `checkpoints/<model-name>/attuner/adapter/`.
Rerun the same training command to resume from its saved optimizer state.
Use a new output directory if the training configuration or GPU count changes.
Since responses are regenerated and software/hardware can differ, new runs are
not guaranteed to reproduce each published score exactly.

## 6. Evaluate after training

```bash
export ADAPTER="$PWD/checkpoints/$(basename "$MODEL")/attuner/adapter"

python -m attuner.benchmark \
  --config "$CONFIG" --model "$MODEL" --gpus "$GPU_IDS" \
  --adapter "$ADAPTER" --methods pic_attuner,full_attuner \
  --output "results/quality/$(basename "$MODEL")/attuner"
```

`pic_attuner` is Attuner with independently cached artifacts. `full_attuner`
applies the same adapter under Full prefill as a control. This command loads the
trained adapter; it does not start training or regenerate teacher responses.

For a quick end-to-end smoke test, use `--datasets musique --limit 2
--max-new-tokens 8` and a separate output directory. Such a subset is not a
formal benchmark result.

## 7. Other baselines

The six methods are isolated in `baselines/`. Their code sources and adaptation
settings are listed in [baselines/README.md](baselines/README.md).

**Training-free quality evaluation:**

```bash
python -m attuner.benchmark \
  --config "$CONFIG" --model "$MODEL" --gpus "$GPU_IDS" \
  --methods ape,epic,cacheblend,agentkvshift \
  --datasets champ,bigcodebench,musique,personamem_v2 \
  --output "results/quality/$(basename "$MODEL")/training_free"
```

**Train KVLink and COMB:** first complete steps 2 and 4. They use the same
mixed12k questions and teacher responses, with their own response-CE objectives.
KVLink trains the backbone and link embeddings; COMB trains its encoder and
cross-attention modules with the decoder frozen. Their memory requirements can
be substantially higher than Attuner's.

```bash
for method in kvlink comb; do
  internal="$method"
  if [ "$method" = comb ]; then internal=encoder_pic; fi
  CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
    -m baselines.train_mixed "$method" \
    --config "$CONFIG" --model "$MODEL" --accumulation 8 \
    --output "checkpoints/$(basename "$MODEL")/baselines/$internal"
done
```

For these baselines, set `--accumulation` to `16 / GPU count` to retain global
batch 16. For a small end-to-end check, use `--data <prepared-subset.jsonl>` with
matching teacher responses, `--global-batch-size 1 --accumulation 1`, and a
separate output directory. A KVLink subset must include at least as many
artifacts in one example as the largest evaluation request, since training
allocates its link-token groups. The full mixed12k mixture covers the supplied
evaluation sets. Evaluation is a separate command:

```bash
python -m attuner.benchmark \
  --config "$CONFIG" --model "$MODEL" --gpus "$GPU_IDS" \
  --methods kvlink,comb \
  --training-dir "checkpoints/$(basename "$MODEL")/baselines" \
  --datasets champ,bigcodebench,musique,personamem_v2 \
  --output "results/quality/$(basename "$MODEL")/training_based"
```

All seven datasets, including TheoremQA, are supported by the common quality
entry point. Method names in output directories use `encoder_pic` for COMB.

## 8. Measure efficiency separately

![ATTUNER inference: offline artifact prefill and storage, followed by warm-cache loading, online prefill and decoding](assets/inference.png)

*Artifact KV is prepared once and reused across requests. Warm-cache TTFT covers cache loading and assembly, online prefill, and first-token selection; offline cache construction and subsequent decoding are excluded.*

Use `baselines/measure_efficiency.py` for every method. Wait for other workloads
on the selected GPU to finish. This entry point does not enforce a GPU-occupancy
gate; avoiding concurrent work is the operator's responsibility.

```bash
python -m baselines.measure_efficiency \
  --config "$CONFIG" --model "$MODEL" --gpu 0 \
  --adapter "$ADAPTER" --merge-adapter \
  --datasets champ,bigcodebench,musique,personamem_v2 \
  --methods full,pic,position_oracle,pic_attuner \
  --output "results/ttft/$(basename "$MODEL")/attuner"
```

This merges query updates for online Attuner inference while constructing
artifact caches using the original base weights. To measure references before
training, omit `--adapter`, `--merge-adapter` and `pic_attuner`.

Training-free methods:

```bash
python -m baselines.measure_efficiency \
  --config "$CONFIG" --model "$MODEL" --gpu 0 \
  --methods full,pic,ape,epic,cacheblend,agentkvshift \
  --output "results/ttft/$(basename "$MODEL")/training_free"
```

Trained methods:

```bash
python -m baselines.measure_efficiency \
  --config "$CONFIG" --model "$MODEL" --gpu 0 \
  --methods full,kvlink,comb \
  --training-dir "checkpoints/$(basename "$MODEL")/baselines" \
  --output "results/ttft/$(basename "$MODEL")/training_based"
```

To measure single-artifact tasks, set
`--datasets theoremqa,logicbench,medcalcbench`. The default runs use all examples,
batch size 1, five untimed warm-up requests and one timed first-token generation
per example. Reusable KV is in CPU RAM before timing. The timer includes RAM
lookup, GPU transfer, assembly, online repair/prefill and greedy first-token
selection; it excludes model loading, tokenization, offline cache construction,
subsequent generation and scoring.

Each method/dataset directory contains `timings.jsonl` and `summary.json`.
Speedup uses the Full median divided by the method median on matched examples
from the same timing run. These are timings of our common Qwen3 ports, not of
the upstream projects' original serving engines.

## Sources and license

- [SRA-Bench / SR-Agents](https://github.com/oneal2000/SR-Agents)
- [MuSiQue](https://github.com/StonyBrookNLP/musique)
- [PersonaMem-v2](https://github.com/bowen-upenn/PersonaMem-v2)
- [APE](https://github.com/Infini-AI-Lab/APE), [EPIC](https://github.com/DerekHJH/epic),
  [CacheBlend](https://github.com/YaoJiayi/CacheBlend),
  [KVLink](https://github.com/UCSB-NLP-Chang/KVLink),
  [COMB](https://github.com/shijuzhao/Comb)

Original code: [Apache-2.0](LICENSE). Third-party code and datasets retain their
own licenses; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

If you use ATTUNER in your research, please cite our paper:

```bibtex
@misc{chen2026attunerrecomputationfreekvcache,
  title         = {ATTUNER: Recomputation-Free Agentic Context KV Reuse},
  author        = {Xinghao Chen and Junnan Dong and Cai Ke and Chak Tou Leong and Haocheng Sun and Keyu Chen and Siyu An and Ruizhi Qiao and Xing Sun and Wenjie Li and Xiaoyu Shen},
  year          = {2026},
  eprint        = {2609.36722},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2609.36722}
}
```
