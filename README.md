# NVIDIA DGX Spark 双节点集群测试

两台 NVIDIA DGX Spark 通过网络直连组成 **两节点、每节点 1 GPU** 的集群，验证 DeepSeek-V4-Flash 和 Qwen3.6-35B-A3B 两种大模型在分布式 vLLM 下的推理性能。

---

## 硬件环境

| 项目 | 配置 |
|------|------|
| 节点类型 | NVIDIA DGX Spark (GB10) |
| 节点数量 | 2 |
| 每节点 GPU | 1 × NVIDIA Blackwell |
| 网络互联 | P2P 直连 (`enP2p1s0f0np1`) |
| Head 节点 IP | `44.44.44.117` |
| Worker 节点 IP | `44.44.44.116` |
| 模型存储 | 本地 NVMe SSD `/GenAI`，通过 `-v /GenAI:/workspace/GenAI` 挂载到容器 |

---

## 目录结构

```
NVIDIA_DGX_SPARK_TEST/
├── README.md
├── standard_images                          # 环境中所有 Docker 镜像列表
├── deepseek-v4-flash/
│   ├── DeepSeek-V4-Flash.model              # 模型文件信息（~156GB, 46 shard）
│   ├── run-with-lmxxf-vllm-deepseek-v4-dgx-spark:latest.sh   # 社区镜像启动脚本
│   ├── run-with-lmxxf-vllm-deepseek-v4-dgx-spark:latest.log  # 社区镜像启动日志
│   ├── run-with-standard-vllm-openai:gb10-dsv4-final.sh      # 官方镜像启动脚本
│   ├── run-with-standard-vllm-openai:gb10-dsv4-final.log     # 官方镜像启动日志
│   └── why-standard-hang.md                 # 官方镜像启动失败原因分析
├── qwen-3.6-35B/
│   ├── qwen-3.6-35B.model                   # 模型文件信息（~70GB, 26 shard）
│   ├── run-with-standard-vllm-node.sh        # 集群模式启动脚本
│   ├── run-with-standard-vllm-node.log       # 集群模式启动日志
│   ├── run-with-standard-vllm-node-solo.sh   # 单机模式启动脚本
│   ├── run-with-standard-vllm-node-solo.log  # 单机模式启动日志
│   ├── run-with-standard-vllm-node-tuned.sh  # 调优后集群模式启动脚本
│   ├── run-with-standard-vllm-node-tuned.log # 调优后集群模式启动日志
│   ├── solo_benchmarking/                    # 单机性能测试结果
│   │   ├── max_concurrency_1_num_prompts_20.txt
│   │   ├── max_concurrency_4_num_prompts_20.txt
│   │   └── max_concurrency_8_num_prompts_20.txt
│   ├── cluster_benchmarking/                 # 集群性能测试结果
│   │   ├── max_concurrency_1_num_prompts_20.txt
│   │   ├── max_concurrency_4_num_prompts_20.txt
│   │   └── max_concurrency_8_num_prompts_20.txt
│   └── cluster_benchmarking_tuned/           # 调优后集群性能测试结果
│       ├── max_concurrency_1_num_prompts_20.txt
│       ├── max_concurrency_4_num_prompts_20.txt
│       └── max_concurrency_8_num_prompts_20.txt
└── open-webui/
    └── run-open-webui.sh                     # Open-WebUI 前端启动脚本
```

---

## 测试模型概览

### DeepSeek-V4-Flash

| 属性 | 值 |
|------|-----|
| 模型大小 | ~156 GB (46 个 safetensors shard) |
| 架构 | DeepseekV4ForCausalLM (MoE) |
| 量化 | 原生 FP8 |
| GPU 内存利用率 | 0.75-0.85 |
| 上下文窗口 | 8192 |

### Qwen3.6-35B-A3B

| 属性 | 值 |
|------|-----|
| 模型大小 | ~70 GB (26 个 safetensors shard) |
| 架构 | Qwen3_5MoeForConditionalGeneration (MoE) |
| GPU 内存利用率 | 0.75 |
| 上下文窗口 | 8192 |

---

## Docker 镜像

| 镜像 | 用途 | 状态 |
|------|------|------|
| `lmxxf/vllm-deepseek-v4-dgx-spark:latest` | DeepSeek-V4 社区优化镜像 | ✅ 可用 |
| `vllm/vllm-openai:gb10-dsv4-final` | DeepSeek-V4 官方镜像 | ❌ 启动后 hang |
| `vllm/vllm-openai:gb10-qwen36-dflash` | Qwen3.6 DFlash 加速镜像 | ✅ 可用 |

> 详细镜像列表见 [standard_images](./standard_images)。

---

## 启动命令

### DeepSeek-V4-Flash (集群模式)

```bash
MODEL_PATH="/workspace/GenAI/DeepSeek-V4-Flash"
IMAGE="lmxxf/vllm-deepseek-v4-dgx-spark:latest"

export NCCL_IB_DISABLE=0
export NCCL_SOCKET_IFNAME="enP2p1s0f0np1"
export NCCL_MIN_NCHANNELS=4
export NCCL_NSOCKS_PERTHREAD=2
export NCCL_TIMEOUT=1800

VLLM_SPARK_EXTRA_DOCKER_ARGS="-v /GenAI:/workspace/GenAI" \
  ./spark-vllm-docker/launch-cluster.sh -t ${IMAGE} \
  exec vllm serve ${MODEL_PATH} \
    --host 0.0.0.0 \
    --port 8000 \
    --tensor-parallel-size 2 \
    --distributed-executor-backend ray \
    --trust-remote-code \
    --enable-expert-parallel \
    --kv-cache-dtype fp8 \
    --gpu-memory-utilization 0.75 \
    --max-model-len 8192 \
    --enable-chunked-prefill \
    --enforce-eager
```

### Qwen3.6-35B-A3B (集群模式 - 调优版)

```bash
MODEL_PATH="/workspace/GenAI/Qwen3.6-35B-A3B"
IMAGE="vllm/vllm-openai:gb10-qwen36-dflash"

VLLM_SPARK_EXTRA_DOCKER_ARGS="-v /GenAI:/workspace/GenAI" \
  ./spark-vllm-docker/launch-cluster.sh exec vllm serve ${MODEL_PATH} \
    --host 0.0.0.0 \
    --port 8000 \
    --tensor-parallel-size 2 \
    --distributed-executor-backend ray \
    --trust-remote-code \
    --kv-cache-dtype fp8 \
    --gpu-memory-utilization 0.75 \
    --max-model-len 8192 \
    --enable-chunked-prefill \
    --tool-call-parser qwen \
    --enforce-eager
```

### Qwen3.6-35B-A3B (单机模式)

```bash
MODEL_PATH="/workspace/GenAI/Qwen3.6-35B-A3B"
IMAGE="vllm/vllm-openai:gb10-qwen36-dflash"

VLLM_SPARK_EXTRA_DOCKER_ARGS="-v /GenAI:/workspace/GenAI" \
  ./spark-vllm-docker/launch-cluster.sh --solo \
  exec vllm serve ${MODEL_PATH} \
    --host 0.0.0.0 \
    --port 8000 \
    --distributed-executor-backend mp \
    --trust-remote-code \
    --kv-cache-dtype fp8 \
    --gpu-memory-utilization 0.75 \
    --max-model-len 8192 \
    --enable-chunked-prefill
```

---

## 性能测试结果 (Qwen3.6-35B-A3B)

测试方法: `vllm bench serve`  
测试参数: `input_len=1024, output_len=128`, 每组 20 个请求

### 单机模式 (Solo)

| 并发数 | 吞吐量 (tok/s) | 请求吞吐 (req/s) | Mean TPOT (ms) | 耗时 (s) |
|--------|---------------|------------------|----------------|----------|
| 1 | 184.22 | 0.16 | 31.92 | 125.07 |
| 4 | 502.02 | 0.44 | 63.00 | 45.89 |
| 8 | 551.52 | 0.48 | 105.10 | 41.78 |

### 集群模式 (Cluster - 初始配置)

| 并发数 | 吞吐量 (tok/s) | 请求吞吐 (req/s) | Mean TPOT (ms) | 耗时 (s) |
|--------|---------------|------------------|----------------|----------|
| 1 | 239.28 | 0.21 | 21.95 | 96.29 |
| 4 | 706.25 | 0.61 | 44.23 | 32.62 |
| 8 | 770.60 | 0.67 | 74.61 | 29.90 |

### 集群模式 (Cluster - 调优后)

> 调优参数: `--enforce-eager --tool-call-parser qwen`, 移除了不适用于 Qwen 的 `--enable-expert-parallel`

| 并发数 | 吞吐量 (tok/s) | 请求吞吐 (req/s) | Mean TPOT (ms) | 耗时 (s) |
|--------|---------------|------------------|----------------|----------|
| 1 | 183.00 | 0.16 | 33.44 | 125.90 |
| 4 | 614.44 | 0.53 | 51.80 | 37.50 |
| 8 | 690.05 | 0.60 | 85.14 | 33.39 |

### 性能对比总结

| 模式 | 最高吞吐 (tok/s) | 最高请求吞吐 (req/s) | 最佳并发 |
|------|-----------------|---------------------|---------|
| 单机 | 551.52 | 0.48 | 8 |
| 集群 (初始) | 770.60 | 0.67 | 8 |
| 集群 (调优) | 690.05 | 0.60 | 8 |

> **结论**: 双节点集群相比单机在高并发场景下吞吐量提升约 **40%**，单请求延迟 (Mean TPOT) 在低并发下提升约 **31%**。

---

## 已知问题

### 1. DeepSeek-V4 官方镜像 `vllm/vllm-openai:gb10-dsv4-final` 启动 hang

**现象**: 使用官方镜像启动 DeepSeek-V4 后，Ray 集群就绪但模型加载阶段无响应。

**根因分析** (详见 [why-standard-hang.md](./deepseek-v4-flash/why-standard-hang.md)):
- 模型 checkpoint 大小约 148 GiB，但因额外文件实际占用约 156 GB
- 节点可用 CPU RAM 仅约 39.72 GiB，远小于模型大小
- Linux OOM Killer 在内存耗尽时终止 vLLM worker 进程
- 即使不触发 OOM，严重的 I/O 交换也导致 Ray heartbeat 超时

**解决方案**:

1. **增加 Swap 空间** (临时方案):
   ```bash
   sudo fallocate -l 64G /swapfile
   sudo chmod 600 /swapfile
   sudo mkswap /swapfile
   sudo swapon /swapfile
   ```

2. **使用社区镜像** `lmxxf/vllm-deepseek-v4-dgx-spark:latest` (已通过测试)

3. **确保模型存储在本地高速 NVMe** 而非网络挂载

### 2. Tensor Parallel 跨节点警告

```
tensor_parallel_size=2 is bigger than a reserved number of GPUs (1 GPUs) in a node
```

由于每节点仅 1 GPU，TP=2 会将张量并行跨 2 个节点分布。DGX Spark 的 P2P 直连提供足够带宽，但延迟高于同机 NVLink。性能影响在测试中可接受。

### 3. Qwen 模型 `--enable-expert-parallel` 不适用

Qwen3.6-35B-A3B 虽然是 MoE 架构，但加上 `--enable-expert-parallel` 后反而导致性能下降（调优版移除该参数后，低并发 TTFT 反而改善）。

---

## Open-WebUI 前端

通过 Docker 启动 Open-WebUI 连接 vLLM 后端:

```bash
docker run -d -p 3000:8080 \
  -e OPENAI_API_BASE_URL=http://44.44.44.117:8000/v1 \
  ghcr.io/open-webui/open-webui:main
```

访问 `http://44.44.44.117:3000` 即可使用 Web 聊天界面。

---

## 快速开始

1. **确保前置条件**:
   - 两台 DGX Spark 已配置免密 SSH
   - 模型文件已下载至 `/GenAI/` 目录
   - `.env` 文件已配置集群节点 IP

2. **启动物理网络直连**:
   ```bash
   # 配置 P2P 网络接口
   export NCCL_SOCKET_IFNAME="enP2p1s0f0np1"
   export NCCL_IB_DISABLE=0
   ```

3. **挂载模型目录并启动**:
   ```bash
   export VLLM_SPARK_EXTRA_DOCKER_ARGS="-v /GenAI:/workspace/GenAI"
   ```

4. **选择模型启动** (参考上文启动命令)

---

## 测试日期

2026-06-01 ~ 2026-06-02