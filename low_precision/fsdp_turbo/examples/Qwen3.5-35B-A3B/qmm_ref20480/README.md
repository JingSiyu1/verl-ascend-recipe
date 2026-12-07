# Qwen3.5-35B-A3B MXFP8 GRPO，QMM 与 EP 本地权重同步

这个示例整理了 2026-12-07 的单机八卡配置。训练使用 FSDPTurbo，推理使用 vLLM-Ascend。共享专家保留原生 MXFP8 QuantMatmul（QMM）。实验目标是对比共享专家多流执行，并将 Ref 的每卡 token 上限提高到 20480。

## 安装与运行

在 Linux、Python 3.12、CANN 9.2 和八张 Ascend A5 上使用。驱动与编译环境准备见[安装指南](../../../install-guide.md)。从仓库根目录执行下面的命令。请使用独立的依赖目录和虚拟环境，避免与默认配方的补丁混用。

```bash
export WORK_DIR="$HOME/qwen35-qmm-deps"
export VENV_DIR="$WORK_DIR/.venv"
export CANN_ENV=/usr/local/Ascend/ascend-toolkit/set_env.sh
recipe="$PWD/low_precision/fsdp_turbo"
example="$recipe/examples/Qwen3.5-35B-A3B/qmm_ref20480"

FSDPTURBO_RECIPE=qmm_ref20480 bash "$recipe/install.sh"
source "$VENV_DIR/bin/activate"

# 按实际位置设置绝对路径。已有量化描述目录时可跳过生成步骤。
export MODEL_PATH=/data/models/Qwen3.5-35B-A3B-MXFP8
export TRAIN_FILE=/data/geo3k/train.parquet
export TEST_FILE=/data/geo3k/test.parquet
python "$recipe/../tool/smart_create_quant_weight_dir.py" \
    /data/models/Qwen3.5-35B-A3B "$MODEL_PATH" \
    --profile qwen3_5_moe --exclude_pattern '.*linear_attn\..*'

# 只检查补丁并展开 Hydra 配置
bash "$example/run.sh" --cfg job

# 确认八卡空闲后启动。OUT_DIR 应为尚未创建的目录。
OUT_DIR="$WORK_DIR/run-overlap" bash "$example/run.sh"
```

日志写入 `OUT_DIR/run.log`，版本信息写入 `manifest.tsv`，采集结果在 `profiling/`。默认计划 20 步，第 5 步采集。原实验完成了 17 个完整步。使用 `PROFILE_STEP=0` 可关闭采集。短窗口主要覆盖生成初期，评估稳定 Decode 需要另选采集窗口。

在同一机器单独比较多流开关时，保持其余参数、输入和权重不变，使用新的输出目录。训练采样会造成两轮轨迹分叉，比较时同时记录输出长度、慢步和每输出 token 耗时。

```bash
SHARED_OVERLAP=false OUT_DIR="$WORK_DIR/run-single-stream" bash "$example/run.sh"
```

## 本轮配置

| 项目 | 默认值 |
| --- | --- |
| 数据与采样 | Geo3K，每步 128 个 prompt，每个生成 5 条，输入上限 1024，输出上限 2048 |
| Actor | FSDP8、EP8，动态微批上限 28672，CPU offload，QKV 激活量化复用，复用专家分发切分信息 |
| Ref | 动态微批上限 20480 |
| Rollout | TP4、DP2、EP8，最多 320 条并发序列，单轮 token 预算 8192，前缀缓存、分块 Prefill、FULL_DECODE_ONLY |
| 共享专家 | DP 切分 token，默认开启多流，Gate-Up 与 Down 保持 QMM |
| Logprob | Rollout 返回 logprob，训练使用 bypass，Rollout logprob 预算 8192 |
| 权重同步 | 专家名索引、weight/scale 候选复用、按 EP rank 筛选本地专家 |
| 其他 | CPU_AFFINITY_CONF=1，关闭 FSDP 低精 AllGather 和启动时在线权重量化 |

## 代码来源及验证

安装器将[四份独立补丁](../../../patch/qmm_ref20480/)直接应用于下表基点。每份均包含该组件所需的基础改动。不要叠加默认配方的补丁。完整基点在 [install.sh](../../../install.sh) 中固定。

| 组件 | 公开基点 | 本轮内容 |
| --- | --- | --- |
| verl | `07ba1a854` | ModelSlim 导出、名称转换、GDN 排布、EP 本地专家映射与同步。实验来源 `55e541f7` |
| vLLM | `ced6857` | 专家名称索引和配对查找，来源 `caa3d99` |
| vLLM-Ascend | `59ebc4384` | Attention 适配和 MXFP8 权重处理。保留原 QMM 路径 |
| FSDPTurbo | `51e398a24` | 按运行源码重建 GDN 与 FLA 的接口兼容补丁 |
| torchao-ascend / MindSpeed-Ops | `a92753dee` / `b1ef3adcf` | 使用固定版本 |

[Ray Worker 钩子](ep_local_export_e2e.py)整合了原实验的 QKV 复用逻辑（来源 `cf47c08`）和 EP 布局检查。它只在 Actor 前反向启用投影组内复用，保留独立的矩阵乘。原实验的多个启动入口合并为 [run.sh](run.sh)，机器路径改由环境变量传入。

检查日志中的 `ACTOR_QKV_REUSE`，量化 kernel 次数应少于请求次数。检查每次同步的 `EP_LOCAL_E2E_LAYOUT`，本模型在 EP8 下每 rank 应持有 32 个本地专家。更换模型或并行度时要同步调整该检查。首次验证还应核对生成内容、非零梯度更新后的权重同步和固定请求 logprob。开关对照应使用同一份更新权重。
