# 原生推理部署指南：vLLM (>=0.34)、SGLang (>=1.0) 与 LMCache

<p><a href="SERVING.md">English</a> | <b>简体中文</b></p>

> 关于架构设计背景、系统性能剖析、消融实验与未来展望，请参阅我们的 [博客（中英双语）](https://skycxh.github.io/blog/2026/attuner-vllm-sglang-serving/?lang=zh)。

ATTUNER 仅对在线查询投影（`q_proj` LoRA）做轻量适配，离线上下文 KV 缓存 100% 保持原版底座模型冻结。这一特性使我们无需维护魔改引擎分支，即可直接对接官方原版 **vLLM V1**（`AttunerPICConnector`）与 **SGLang 1.0+**（`AttunerPICRadixCache`），并共享同一套引擎无关的 `ArtifactKVStore`。

## 核心架构特性

1. **双引擎原生集成（无需维护魔改分支）**：
   - **vLLM (>=0.34)**：通过 `src/attuner/serving/vllm_pic_connector.py` 直接实现官方 `KVConnectorBase_V1` 接口，将位置无关的离线 KV 直接注入 PagedAttention 显存块（支持 `b_h_n_2d`、`kv_first`、`block_first` 三种布局），并与 L1 GPU 前缀缓存协同（开启 `enable_prefix_caching=True`，按 `[0, num_computed_tokens)` 跳过已命中前缀）。
   - **SGLang (>=1.0)**：通过 `src/attuner/serving/sglang_pic_adapter.py` 与 `src/attuner/serving/_sglang_bootstrap/sitecustomize.py` 挂载到 `UnifiedRadixCache` / `RadixCache`，并内置适配官方 SGLang 1.0 的 GQA 精确 Q-only LoRA 兼容 Hook。
   - **跨引擎共享 `ArtifactKVStore`**：由任一引擎离线构建的底座 KV 缓存，另一引擎均可 100% 直接复用，无需格式转换。
2. **单核融合 Triton KV Scatter**（`src/attuner/serving/triton_kv_kernels.py`）：
   - 用单个融合 Triton 内核（`grid=(T, L)`）替代 36 层（vLLM）/ 72 次（SGLang）Python 散射循环；无 CUDA 或 Triton 时自动回退 PyTorch 实现。
3. **半内存 Token-First 零拷贝锁页 DMA**（`src/attuner/serving/kv_store.py`）：
   - `pack_mode="packed"`（vLLM）丢弃冗余的 raw 拷贝，立省 50% 主机内存，并以 Token-First `[T, L, H_kv, 2*D]` 锁页布局存储，保证任意 L1 跳过或块对齐切片 `[lo:hi]` 始终保持连续且锁页，走真异步 PCIe DMA。
   - `pack_mode="split"`（SGLang）先整块连续锁页 DMA 到 GPU，再在 GPU 侧做零拷贝切片，既保住满速异步传输，又严格保护共享的 `[0, start_token)` L1 前缀槽位。
4. **两种零重训部署形态**：
   - **Merged HF 合并权重（`--mode merged`）**：离线 KV 使用原版底座权重构建，在线推理加载合并后的 `W_q' = W_q + (alpha/r) B A`，解码零额外 LoRA 开销。
   - **单引擎动态 PEFT LoRA（`--mode peft_lora`）**：单个 `--enable-lora` 引擎在关闭 LoRA（`lora_request=None` / `lora_path=None`）时构建冷缓存，在线请求时启用导出的 PEFT 适配器。

---

## 1. 环境安装

建议为推理引擎创建独立的虚拟环境，使 vLLM / SGLang 所需的 PyTorch、Transformers 与 FlashInfer 版本与训练环境锁定的 `torch==2.8.0` / `transformers==4.57.1` 隔离：

```bash
# vLLM V1 推理环境（推荐 Python 3.12）
pip install "vllm>=0.34.0" "safetensors>=0.4" pyyaml numpy tqdm
pip install --no-deps -e .

# SGLang 1.0 推理环境（推荐 Python 3.12）
pip install "sglang>=1.0.0" "safetensors>=0.4" ninja pyyaml numpy tqdm
pip install --no-deps -e .
```

## 2. 导出部署权重与构建离线 KV 缓存库

```bash
# 2a. 导出零开销 Merged HF 权重与/或标准 PEFT LoRA 适配器
python -m attuner.export \
  --adapter checkpoints/Qwen3-4B/attuner/adapter \
  --base-model models/Qwen3-4B \
  --merged-out models/Qwen3-4B-Attuner-Merged \
  --peft-out models/Qwen3-4B-Attuner-PEFT \
  --overwrite

# 2b. 构建底座模型的离线上下文 KV 缓存库（vLLM 与 SGLang 通用）
python -m attuner.serving.bench_paper_suite build-store \
  --dataset musique \
  --jsonl data/prepared/musique/test.jsonl \
  --store-dir /tmp/attuner_pic_kv_store \
  --base-model models/Qwen3-4B \
  --merged-model models/Qwen3-4B-Attuner-Merged
```

在自定义在线应用中，请在发送请求前通过 `ArtifactKVStore(store_dir).register_layout(token_ids, spans, prefix_end)` 注册每条 Prompt 的片段拼装布局（最小示例可参考 `bench_paper_suite.py:_register_mode_layouts`）。若服务端在 `load` 模式下启动时发现 `store_dir` 为空，会打印提示告警并自动回退至标准完整预填充，直到缓存条目与布局就绪。

### 当前支持范围与工程边界

- **单卡 Worker（`tp_size=1`）**：当前 `AttunerPICConnector` 与 `AttunerPICRadixCache` 显式限制 `tp_size=1`，并在启动时通过 `store_meta.json` 校验缓存几何信息（层数、KV 头数、Head 维度与数据类型）。
- **连续前缀对齐**：原版 vLLM V1 要求外部 KV 注入按 `block_size`（通常为 `16`）整数倍对齐，尾部最多在线重算 `block_size - 1` 个 token；SGLang 在 `page_size=1` 下支持逐 token 精确注入。
- **多文档间分隔符**：为在不拆分多轮调度的前提下向原版引擎注入单段连续前缀 `[0, prefix_end)`，多文档间的极短分隔符（通常 1–4 token）采用独立缓存，而主仓 `attuner.runtime` 在线编码这些分隔符。
- **基准 L1 基线口径**：全量 6 数据集吞吐表中，`Full` 关闭 L1 前缀缓存（`enable_prefix_caching=False` / `disable_radix_cache=True`）以对齐论文完整重算基线，`PIC+ATTUNER` 开启 L1+L2 协同。在 `bench_paper_suite.py` 中传入 `--full-enable-prefix-cache` 可测同 L1 基线，或参考下方 A100 BigCodeBench 消融表中纯 L2（`260.7 s`）与 L1+L2（`160.5 s`）的拆分结果。

## 3. 启动原生 vLLM V1（`AttunerPICConnector`）

```bash
# Merged 合并权重模式（零 LoRA 开销；追加 --exec 可直接启动服务）
python -m attuner.serving.serve vllm \
  --base-model models/Qwen3-4B \
  --merged-model models/Qwen3-4B-Attuner-Merged \
  --mode merged \
  --kv-backend attuner_pic \
  --kv-store-dir /tmp/attuner_pic_kv_store \
  --max-memory-gb 32

# 单引擎动态 PEFT LoRA 模式
python -m attuner.serving.serve vllm \
  --base-model models/Qwen3-4B \
  --peft-adapter models/Qwen3-4B-Attuner-PEFT \
  --mode peft_lora \
  --kv-backend attuner_pic \
  --kv-store-dir /tmp/attuner_pic_kv_store \
  --max-memory-gb 32
```

## 4. 启动原生 SGLang 1.0（`AttunerPICRadixCache`）

```bash
# Merged 合并权重模式（追加 --exec 可直接启动服务）
python -m attuner.serving.serve sglang \
  --base-model models/Qwen3-4B \
  --merged-model models/Qwen3-4B-Attuner-Merged \
  --mode merged \
  --kv-store-dir /tmp/attuner_pic_kv_store \
  --max-memory-gb 32

# 单引擎动态 PEFT LoRA 模式
python -m attuner.serving.serve sglang \
  --base-model models/Qwen3-4B \
  --peft-adapter models/Qwen3-4B-Attuner-PEFT \
  --mode peft_lora \
  --kv-store-dir /tmp/attuner_pic_kv_store \
  --max-memory-gb 32
```

## 5. 可选：原版 vLLM + LMCache 0.5.x（`LMCacheMPConnector`）

```bash
python -m attuner.serving.lmcache_bridge \
  --base-model models/Qwen3-4B \
  --merged-model models/Qwen3-4B-Attuner-Merged \
  --mode merged \
  --kv-backend lmcache_mp \
  --chunk-size 64
```

---

## 6. 单元测试与效率基准复现

```bash
# 1. 运行全部单元测试（导出数学等价、Paged/Radix 读写、vLLM/SGLang 生命周期、Triton 逐比特对齐与内存上限）
PYTHONPATH=src python -m unittest discover -s tests -p "test_*.py" -v

# 2. 融合 Triton Scatter 微基准（Qwen3-4B: L=36, H_kv=8, D=128）
PYTHONPATH=src python -m attuner.serving.bench_triton_scatter \
  --layers 36 --kv-heads 8 --head-dim 128 --block-size 16 \
  --lengths 512,2048,4096,8192

# 3. 单请求 512–8K TTFT / TPOT / E2E 扩展基准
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

## 7. 详细效率实测数据（`Qwen3-4B`，`L16–33` 适配器）

### Triton 融合 Scatter 微基准（NVIDIA A100-SXM4-40GB，`L=36, H_kv=8, D=128, bf16`）

全部长度均通过 `torch.equal` 验证与 PyTorch 参考实现 **100% 逐比特一致**：

| 注入长度（KV 体积） | vLLM 循环 | **vLLM Triton** | vLLM 加速比 | SGLang 循环 | **SGLang Triton** | SGLang 加速比 |
|---|---:|---:|---:|---:|---:|---:|
| `512`（`72 MB`） | `0.770 ms` | **`0.150 ms`** | **`5.15×`** | `1.141 ms` | **`0.148 ms`** | **`7.73×`** |
| `2048`（`288 MB`） | `1.697 ms` | **`0.487 ms`** | **`3.48×`** | `1.195 ms` | **`0.480 ms`** | **`2.49×`** |
| `4096`（`576 MB`） | `3.204 ms` | **`0.945 ms`** | **`3.39×`** | `1.967 ms` | **`0.920 ms`** | **`2.14×`** |
| `8192`（`1152 MB`） | `6.155 ms` | **`1.835 ms`** | **`3.35×`** | `3.659 ms` | **`1.787 ms`** | **`2.05×`**（`~1.29 TB/s`） |

### A100-40GB 连续批处理逐项优化消融（`bs=0`，`max_memory_gb=32.0`）

| 数据集 / 分片 | 配置 | 总耗时 | 相比旧版 PIC | 相比 A100 Full |
|---|---|---:|---:|---:|
| **BigCodeBench**（`n=667`） | vLLM Full 基线 | `326.7 s` | — | `1.00×` |
| **BigCodeBench**（`n=667`） | vLLM PIC+ATTUNER 旧版（36 层循环，关 L1） | `350.0 s` | `1.00×` | `0.93×` |
| **BigCodeBench**（`n=667`） | vLLM + Triton + 半内存 Token-First（关 L1） | **`260.7 s`** | **`1.34×`** | **`1.25×`** |
| **BigCodeBench**（`n=667`） | **vLLM + Triton + 半内存 Token-First + 开 L1** | **`160.5 s`** | **`2.18×`** | **`2.04×`** |
| **MuSiQue Shard 0**（`n=805`，`28.1 GB`） | **vLLM / SGLang 优化版（100% 驻留 RAM）** | **`13.81 s` / `25.05 s`** | **`~10.6×` / `~2.41×`** | **`~1.86×` / `~1.10×`** |

### 全量 6 数据集连续批处理吞吐（NVIDIA L4 24GB，`n = 5,914`，`bs=0`，100% 驻留主机内存）

| 数据集（样本数） | `vLLM Full` | **`vLLM PIC+ATTUNER`** | **vLLM 加速比** | `SGLang Full` | **`SGLang PIC+ATTUNER`** | **SGLang 加速比** |
|---|---:|---:|---:|---:|---:|---:|
| **BigCodeBench**（`667`） | `1723.4 s` | **`825.9 s`** | **`2.09×`** | `1858.9 s` | **`776.9 s`** | **`2.39×`** |
| **LogicBench**（`760`） | `1044.0 s` | **`521.6 s`** | **`2.00×`** | `1164.8 s` | **`524.0 s`** | **`2.22×`** |
| **MuSiQue**（`2,417`） | `341.1 s` | **`172.7 s`** | **`1.98×`** | `351.0 s` | **`226.2 s`** | **`1.55×`** |
| **CHAMP**（`223`） | `822.0 s` | **`568.0 s`** | **`1.45×`** | `755.0 s` | **`574.1 s`** | **`1.32×`** |
| **MedCalc-Bench**（`1,100`） | `1267.5 s` | **`881.4 s`** | **`1.44×`** | `1447.3 s` | **`968.1 s`** | **`1.49×`** |
| **TheoremQA**（`747`） | `754.5 s` | **`601.2 s`** | **`1.25×`** | `751.2 s` | **`701.6 s`** | **`1.07×`** |
| **总计（`5,914` 条）** | **`5952.5 s`** | **`3570.8 s`** | **`1.67×`** | **`6328.1 s`** | **`3770.9 s`** | **`1.68×`** |
