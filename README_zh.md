# ATTUNER: 零重算的智能体上下文 KV 复用

<p align="center">
  <a href="https://arxiv.org/abs/2609.36722"><img src="https://img.shields.io/badge/Paper-arXiv-b31b1b?style=flat-square&amp;logo=arxiv&amp;logoColor=white" alt="Paper"></a>
  <a href="https://skycxh.github.io/attuner-project-page/"><img src="https://img.shields.io/badge/Project_Page-Website-0078D4?style=flat-square" alt="Project Page"></a>
  <a href="#原生推理部署vllm-与-sglang"><img src="https://img.shields.io/badge/Serving-vLLM_%26_SGLang-2ea44f?style=flat-square" alt="Native Serving"></a>
  <a href="https://skycxh.github.io/blog/2026/attuner-vllm-sglang-serving/?lang=zh"><img src="https://img.shields.io/badge/Blog-%E6%8A%80%E6%9C%AF%E5%8D%9A%E5%AE%A2-d97706?style=flat-square" alt="Technical Blog"></a>
  <a href="#引用"><img src="https://img.shields.io/badge/Citation-BibTeX-5B4B8A?style=flat-square" alt="Citation"></a>
</p>

<p align="center">
  <a href="README.md">English</a> | <b>简体中文</b>
</p>

<p align="center"><strong>学会读取冻结缓存，而不必重写缓存。</strong></p>

ATTUNER 仅训练轻量的查询投影（Query Projection）适配器来读取独立预计算并缓存的上下文块（Skill、文档、记忆消息）。底座模型权重与离线存储的上下文 KV 缓存完全冻结不变；每个底座模型只需训练一个共享适配器，即可同时适配技能、文档与记忆三类智能体上下文。

本仓库提供数据准备、Full / PIC / PIC-Pos 评测、教师回复采集、适配器训练、训练后评测、六种对比基线方法，以及面向 vLLM 与 SGLang 的零 Fork 原生推理部署模块。**仓库不包含模型权重与教师回复文件**，也不包含历史实验启动脚本与绘图代码。

![推理期修正、缓存侧训练与 ATTUNER 查询侧适配的对比](assets/overview.png)

*ATTUNER 仅在在线查询侧做轻量适配，保持独立构建的离线上下文 KV 缓存完全不变。*

### News

- **[2026-12]** 新增 **vLLM (>=0.34)** 与 **SGLang (>=1.0)** 原生推理部署支持（支持 Merged HF 与单引擎动态 PEFT LoRA、单核融合 Triton KV Scatter，在 L4 上实现最高 **9.5×** 8K TTFT 与 **1.68×** 端到端吞吐加速）。详见 [原生推理部署](#原生推理部署vllm-与-sglang)、[docs/SERVING.md](docs/SERVING.md) 与 [技术博客](https://skycxh.github.io/blog/2026/attuner-vllm-sglang-serving/?lang=zh)。
- **[2026-09]** 首次公开发布 ATTUNER 代码、复现指南与论文（[arXiv:2609.36722](https://arxiv.org/abs/2609.36722)）。

### Demo

在 Qwen3-4B 的 BigCodeBench 任务上，原速并排展示 Full、PIC 与 ATTUNER 的推理过程：

https://github.com/user-attachments/assets/44e28624-a433-4a57-90b7-b9684e0b13bd

---

## 原生推理部署（vLLM 与 SGLang）

ATTUNER 原生接入官方 **vLLM（>=0.34，V1 `KVConnectorBase_V1`）** 与 **SGLang（>=1.0，`UnifiedRadixCache` / `RadixCache`）**，做到**零引擎 Fork** 与 **0% 离线文档重算**。双引擎共享同一套引擎无关的 `ArtifactKVStore`（`src/attuner/serving/`），同时支持 **Merged HF 合并权重**（在线零 LoRA 开销）与 **单引擎动态 PEFT LoRA** 两种形态，并结合三项系统级优化：

- **单核融合 Triton KV Scatter**（`src/attuner/serving/triton_kv_kernels.py`）：用单个融合 Triton 内核替代 36 层（vLLM）/ 72 次（SGLang）Python 循环（A100-40GB 上 Scatter 提速 `5.15×–7.73×`，8K 下达 `~1.29 TB/s` HBM2 带宽，与 PyTorch 参考实现 100% 逐比特一致，无 CUDA/Triton 时自动回退 PyTorch）。
- **半内存 Token-First 零拷贝锁页 DMA**（`src/attuner/serving/kv_store.py`）：vLLM 侧以 `[T, L, H_kv, 2*D]` 锁页布局单份存储（相比 raw+packed 双份节省 50% 主机内存，任意 L1 跳过或块对齐切片均保持连续锁页），SGLang 侧亦全程保持连续锁页 DMA。
- **L1 GPU 前缀缓存 + L2 PIC 协同**：完整保留引擎原生 L1 GPU 前缀命中（vLLM `enable_prefix_caching=True`；SGLang `UnifiedRadixCache`），仅从 L2 锁页主机内存搬运未命中后缀。

### 快速上手

请使用独立的 serving 虚拟环境（避免 vLLM / SGLang 所需的 PyTorch 版本与训练环境锁定的 `torch==2.8.0` / `transformers==4.57.1` 冲突，安装命令见 [docs/SERVING.md](docs/SERVING.md)），然后按以下步骤导出权重、构建离线 KV 库并启动服务：

```bash
# 1. 导出零开销 Merged HF 权重与/或标准 PEFT LoRA 适配器
python -m attuner.export \
  --adapter "$ADAPTER" \
  --base-model "$MODEL" \
  --merged-out models/Qwen3-4B-Attuner-Merged \
  --peft-out models/Qwen3-4B-Attuner-PEFT \
  --overwrite

# 2. 构建底座模型的离线上下文 KV 缓存库（vLLM 与 SGLang 100% 互通复用）
python -m attuner.serving.bench_paper_suite build-store \
  --dataset musique \
  --jsonl data/prepared/musique/test.jsonl \
  --store-dir /tmp/attuner_pic_kv_store \
  --base-model "$MODEL" \
  --merged-model models/Qwen3-4B-Attuner-Merged

# 3. 启动原生 vLLM V1（AttunerPICConnector；去掉 --exec 可仅打印启动命令）
python -m attuner.serving.serve vllm \
  --base-model "$MODEL" \
  --merged-model models/Qwen3-4B-Attuner-Merged \
  --mode merged --kv-store-dir /tmp/attuner_pic_kv_store --max-memory-gb 32 --exec

# 4. 启动原生 SGLang 1.0（AttunerPICRadixCache，直接复用同一份 KV 缓存库）
python -m attuner.serving.serve sglang \
  --base-model "$MODEL" \
  --merged-model models/Qwen3-4B-Attuner-Merged \
  --mode merged --kv-store-dir /tmp/attuner_pic_kv_store --max-memory-gb 32 --exec
```

关于单引擎动态 PEFT LoRA 模式（`--mode peft_lora`）、自定义 Prompt 布局注册（`ArtifactKVStore.register_layout`）、LMCache 桥接命令及单元测试 / 微基准命令，详见 [docs/SERVING.md](docs/SERVING.md)。

### 实测推理效率（`Qwen3-4B`，Merged）

**单请求 8K 延迟（NVIDIA L4 24GB，热 L2 锁页 RAM / 冷 L1）：**

| 推理引擎 | Full TTFT | PIC + ATTUNER TTFT | TTFT 加速比 | 解码 TPOT | 端到端 E2E（32 tok） |
|---|---:|---:|---:|---:|---:|
| **vLLM 0.34** | `1674.4 ms` | **`176.8 ms`** | **`9.47×`** | `38.0 ms/tok` *（零额外开销）* | **`2.10×`** |
| **SGLang 1.0** | `1631.1 ms` | **`171.9 ms`** | **`9.49×`** *（热 L1 `56.2 ms` / **`29.01×`**）* | `37.6 ms/tok` *（零额外开销）* | **`2.08×`** |

**全量 6 数据集连续批处理端到端吞吐（同一张 NVIDIA L4 24GB，`n = 5,914`，`bs=0`，100% 驻留主机内存；`Full` 为关闭 L1 前缀缓存的完整重算基线，`PIC+ATTUNER` 开启 L1+L2 协同）：**

| 数据集（样本数） | `vLLM Full` | **`vLLM PIC+ATTUNER`** | **vLLM 加速比** | `SGLang Full` | **`SGLang PIC+ATTUNER`** | **SGLang 加速比** |
|---|---:|---:|---:|---:|---:|---:|
| **BigCodeBench** (`667`) | `1723.4 s` | **`825.9 s`** | **`2.09×`** | `1858.9 s` | **`776.9 s`** | **`2.39×`** |
| **LogicBench** (`760`) | `1044.0 s` | **`521.6 s`** | **`2.00×`** | `1164.8 s` | **`524.0 s`** | **`2.22×`** |
| **MuSiQue** (`2,417`) | `341.1 s` | **`172.7 s`** | **`1.98×`** | `351.0 s` | **`226.2 s`** | **`1.55×`** |
| **CHAMP** (`223`) | `822.0 s` | **`568.0 s`** | **`1.45×`** | `755.0 s` | **`574.1 s`** | **`1.32×`** |
| **MedCalc-Bench** (`1,100`) | `1267.5 s` | **`881.4 s`** | **`1.44×`** | `1447.3 s` | **`968.1 s`** | **`1.49×`** |
| **TheoremQA** (`747`) | `754.5 s` | **`601.2 s`** | **`1.25×`** | `751.2 s` | **`701.6 s`** | **`1.07×`** |
| **总计（`5,914` 条）** | **`5952.5 s`** | **`3570.8 s`** | **`1.67×`** | **`6328.1 s`** | **`3770.9 s`** | **`1.68×`** |

在 NVIDIA A100-SXM4-40GB 上，同一套内核与 L1/L2 优化将完整 BigCodeBench（`n = 667`）上的 `vLLM PIC+ATTUNER` 耗时从 `350.0 s`（朴素 36 层 Python 循环，关闭 L1）降至 **`160.5 s`**（相比未优化 PIC 提速 **`2.18×`**；相比 A100 `vLLM Full` `326.7 s` 提速 **`2.04×`**），并在全内存驻留的 MuSiQue Shard 0（`n = 805`）上仅需 **`13.81 s`**。完整微基准与消融数据见 [docs/SERVING.md](docs/SERVING.md)。

---

### 论文复现流程

1. [安装环境](#1-安装环境) 并 [下载底座模型与准备数据集](#2-下载底座模型与准备数据集)。
2. [评测 Full、PIC 与 PIC-Pos](#3-评测-fullpic-与-pic-pos) 作为参考基线。
3. [采集教师回复](#4-采集-full-教师回复)、[训练 ATTUNER](#5-训练-attuner) 并 [评测训练后适配器](#6-训练后评测)。
4. [运行其他对比基线](#7-其他对比基线) 并 [单独测量效率](#8-单独测量效率)。

## 1. 安装环境

请使用 Linux 系统、NVIDIA GPU 及兼容的 CUDA 驱动。

克隆或下载本仓库后执行：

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

`SR-Agents` 会安装评测打分依赖（包含 BigCodeBench 测试库）；`tensorflow-cpu` 用于部分会导入 TensorFlow 的代码任务。**无需 Docker 镜像或外部 `setup.sh`。** BigCodeBench 会在本地子进程中执行生成的代码，请在不含敏感凭据或重要文件的隔离环境中运行（其资源限制并非安全沙箱）。

下文所有命令均在仓库根目录且激活上述环境的条件下执行。核心运行版本锁定为 PyTorch 2.8.0 与 Transformers 4.57.1，包安装不会静默升级 Transformers。

## 2. 下载底座模型与准备数据集

```bash
hf download Qwen/Qwen3-4B --local-dir models/Qwen3-4B
# 可选：在 8B 模型上重复实验
hf download Qwen/Qwen3-8B --local-dir models/Qwen3-8B

python -m attuner.prepare --download
```

该脚本会自动下载官方 SRA-Bench、MuSiQue 与 PersonaMem-v2 原始数据，应用仓库内置的固定样本/技能划分，并写入 `data/prepared/`（不会下载教师回复或已训练适配器）。

| 数据集 | 评测样本数 | 上下文类型 | 评测指标 |
|---|---:|---|---|
| TheoremQA | 747 | 标注技能 | Accuracy |
| LogicBench | 760 | 标注技能 | Accuracy |
| MedCalc-Bench | 1,100 | 标注技能 | Accuracy |
| CHAMP | 223 | 标注技能（多技能） | Accuracy |
| BigCodeBench | 667 | 标注技能（与训练集技能互斥） | pass@1 |
| MuSiQue | 2,417 | 仅支撑文档 | EM / F1 |
| PersonaMem-v2 | 5,000 | 仅相关标注历史消息 | Accuracy |

MuSiQue 使用官方可回答的 **dev 集作为评测集**（因官方测试集答案未公开）；PersonaMem 使用 GT 相关消息设定而非完整对话历史；标准技能 prompt 保留原有分隔符。

共享混合训练集包含 4,000 条 MuSiQue 问题、4,000 条 PersonaMem 问题与 4,000 条合成 BigCodeBench 技能使用问题。合成问题与技能 ID 位于 `data/synthetic/`（不含教师答案）。训练侧的 BigCodeBench 技能与 PersonaMem 人物画像均与评测集严格互斥，具体划分见 `data/splits/`。

若官方 MuSiQue Google Drive 链接不可用，请按 [原作者下载说明](https://github.com/StonyBrookNLP/musique) 手动将 `musique_ans_v1.0_train.jsonl` 放至 `data/raw/musique/train.jsonl`、将 `musique_ans_v1.0_dev.jsonl` 放至 `data/raw/musique/dev.jsonl`，然后重新运行准备脚本（已下载文件会自动复用）。

## 3. 评测 Full、PIC 与 PIC-Pos

设置本地模型路径与配置：

```bash
export MODEL="$PWD/models/Qwen3-4B"
export CONFIG=configs/qwen3_4b.yaml
export GPU_IDS=0,1
```

若跑 8B，请将环境变量改为 `MODEL="$PWD/models/Qwen3-8B"` 与 `CONFIG=configs/qwen3_8b.yaml`，并按需设置 `GPU_IDS`。

```bash
python -m attuner.benchmark \
  --config "$CONFIG" --model "$MODEL" --gpus "$GPU_IDS" \
  --methods full,pic,pic-pos \
  --output "results/quality/$(basename "$MODEL")/reference"
```

默认评测全部 7 个数据集；如需指定子集可加 `--datasets champ,bigcodebench,musique,personamem_v2`。`pic-pos` 为 `position_oracle` 的 CLI 别名。

多卡会自动分片生成；上一个数据集的 CPU 打分可与下一个数据集的 GPU 生成并行执行。质量评测脚本不汇报 TTFT；日志位于各 method/dataset 目录下的 `worker-0.log` 等文件，`predictions.jsonl` 存模型输出，`summary.json` 存最终指标。

重跑相同命令可断点续跑（续跑部分生成的数据集时需保持 GPU 数一致）。若仅打分阶段失败，可追加 `--score-only`（不加载 GPU 模型）。更换权重、数据、适配器或推理设置后请使用新的输出目录。

## 4. 采集 Full 教师回复

仓库不分发预先生成的教师回复。请使用对应底座模型和第 2 步的固定训练问题自行采集：

```bash
python -m attuner.benchmark --collect \
  --config "$CONFIG" --model "$MODEL" --gpus "$GPU_IDS" \
  --output "results/teachers/$(basename "$MODEL")"
```

采集使用关闭思考模式（`enable_thinking=False`）的贪心 Full 预填充，MuSiQue 与 PersonaMem 最多生成 256 token，BigCodeBench 最多 1,024 token，输出及 token ID 保存在 `data/teachers/<model-name>/`。重跑相同命令可续采缺失样本。4B 与 8B 需分别采集，请勿跨模型混用教师回复。

训练时会在这些保存的前缀上重新计算 Full 教师分布，执行的是分布级 KL 蒸馏，而不仅是采样答案的交叉熵监督。

## 5. 训练 ATTUNER

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
  -m attuner.train --config "$CONFIG" --model "$MODEL" \
  --output "checkpoints/$(basename "$MODEL")/attuner"
```

请将 `--nproc_per_node` 设为可见 GPU 数量。

默认超参：全层 L0–35、仅 `q_proj`、`rank=8`、`alpha=16`、AdamW、`lr=2e-4`、1 个 epoch、全局 batch size 16（单卡 micro-batch 为 1，梯度累积步数按卡数自动计算）。Full 教师与 PIC 学生共享完全相同的 prompt 与回复前缀，离线上下文 KV 在关闭适配器状态下构建。

训练完成后适配器导出至 `checkpoints/<model-name>/attuner/adapter/`。重跑同一命令可从优化器状态续训；变更训练配置或卡数时请使用新输出目录。由于教师回复重新生成且软硬件环境存在差异，复现结果不保证与论文表格小数点完全一致。

## 6. 训练后评测

```bash
export ADAPTER="$PWD/checkpoints/$(basename "$MODEL")/attuner/adapter"

python -m attuner.benchmark \
  --config "$CONFIG" --model "$MODEL" --gpus "$GPU_IDS" \
  --adapter "$ADAPTER" --methods pic_attuner,full_attuner \
  --output "results/quality/$(basename "$MODEL")/attuner"
```

`pic_attuner` 表示使用独立缓存上下文的 ATTUNER 推理；`full_attuner` 作为对照在 Full 预填充下挂载同一适配器。该命令仅加载已有适配器评测，不触发训练或重采教师回复。

如需快速端到端冒烟测试，可追加 `--datasets musique --limit 2 --max-new-tokens 8` 并使用单独的输出目录（该子集结果不作为正式基准）。

## 7. 其他对比基线

六种对比方法独立存放在 `baselines/`，源码来源与适配配置详见 [baselines/README.md](baselines/README.md)。

**免训练基线质量评测：**

```bash
python -m attuner.benchmark \
  --config "$CONFIG" --model "$MODEL" --gpus "$GPU_IDS" \
  --methods ape,epic,cacheblend,agentkvshift \
  --datasets champ,bigcodebench,musique,personamem_v2 \
  --output "results/quality/$(basename "$MODEL")/training_free"
```

**训练 KVLink 与 COMB：** 请先完成第 2 步与第 4 步。二者复用相同的 `mixed12k` 问题与教师回复，按各自原始的 response-CE 目标训练（KVLink 训练主干与链接嵌入；COMB 冻结解码器、训练编码器与交叉注意力），显存需求显著高于 ATTUNER。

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

请将 `--accumulation` 设为 `16 / GPU 数` 以保持全局 batch 16。小规模冒烟测试可使用 `--data <prepared-subset.jsonl>`（配对应教师回复）与 `--global-batch-size 1 --accumulation 1`，且 KVLink 子集需包含与最大评测样本同等数量的上下文块。评测命令如下：

```bash
python -m attuner.benchmark \
  --config "$CONFIG" --model "$MODEL" --gpus "$GPU_IDS" \
  --methods kvlink,comb \
  --training-dir "checkpoints/$(basename "$MODEL")/baselines" \
  --datasets champ,bigcodebench,musique,personamem_v2 \
  --output "results/quality/$(basename "$MODEL")/training_based"
```

通用评测入口支持全部 7 个数据集（含 TheoremQA）；输出目录中 COMB 使用内部名称 `encoder_pic`。

## 8. 单独测量效率

![ATTUNER 推理流程：离线上下文预填充与存储，随后在线热缓存加载、在线预填充与解码](assets/inference.png)

*离线上下文 KV 仅构建一次并跨请求复用。热缓存 TTFT 包含缓存加载拼接、在线预填充与首 token 采样，不包含离线缓存构建与后续解码。*

统一使用 `baselines/measure_efficiency.py` 测量所有方法，请确保目标 GPU 无其他并发任务：

```bash
python -m baselines.measure_efficiency \
  --config "$CONFIG" --model "$MODEL" --gpu 0 \
  --adapter "$ADAPTER" --merge-adapter \
  --datasets champ,bigcodebench,musique,personamem_v2 \
  --methods full,pic,position_oracle,pic_attuner \
  --output "results/ttft/$(basename "$MODEL")/attuner"
```

该命令在在线推理时合并查询适配器权重，而离线上下文缓存仍使用原始底座权重构建。如需在训练前测量参考基线，去掉 `--adapter`、`--merge-adapter` 与 `pic_attuner`。

免训练基线：

```bash
python -m baselines.measure_efficiency \
  --config "$CONFIG" --model "$MODEL" --gpu 0 \
  --methods full,pic,ape,epic,cacheblend,agentkvshift \
  --output "results/ttft/$(basename "$MODEL")/training_free"
```

训练型基线：

```bash
python -m baselines.measure_efficiency \
  --config "$CONFIG" --model "$MODEL" --gpu 0 \
  --methods full,kvlink,comb \
  --training-dir "checkpoints/$(basename "$MODEL")/baselines" \
  --output "results/ttft/$(basename "$MODEL")/training_based"
```

如需测量单上下文任务，请指定 `--datasets theoremqa,logicbench,medcalcbench`。默认在全部样本上以 `batch_size=1` 运行 5 次热身与 1 次计时首 token 生成；可复用 KV 在计时前已驻留主机内存，计时覆盖内存查询、GPU 传输、拼接、在线修复/预填充及贪心首 token 选择，不包含模型加载、分词、离线建库、后续生成与打分。

每个 method/dataset 目录输出 `timings.jsonl` 与 `summary.json`，加速比按同次测速中匹配样本的 `Full` 中位数除以目标方法中位数计算。此处测得的是统一 Qwen3 PyTorch 移植版本的计时，而非各上游项目各自的推理引擎。

## 数据来源与开源协议

- [SRA-Bench / SR-Agents](https://github.com/oneal2000/SR-Agents)
- [MuSiQue](https://github.com/StonyBrookNLP/musique)
- [PersonaMem-v2](https://github.com/bowen-upenn/PersonaMem-v2)
- [APE](https://github.com/Infini-AI-Lab/APE), [EPIC](https://github.com/DerekHJH/epic),
  [CacheBlend](https://github.com/YaoJiayi/CacheBlend),
  [KVLink](https://github.com/UCSB-NLP-Chang/KVLink),
  [COMB](https://github.com/shijuzhao/Comb)

本仓库原创代码采用 [Apache-2.0](LICENSE) 协议；第三方代码与数据集保留其各自协议，详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 引用

如果本工作对您的研究有帮助，欢迎引用我们的论文：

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
