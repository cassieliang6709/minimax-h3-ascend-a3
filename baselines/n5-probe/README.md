---
license: apache-2.0
pipeline_tag: text-to-image
hardware: NPU
tags:
  - NPU
  - Ascend
  - vLLM-Omni
  - text-to-image
---

# MiniMax-H3-Image · 昇腾 A3 · n5-probe

本版计算与 n5 完全相同，只在启动脚本里加了一段设备日志。五个源码文件与 n5 逐字节相同，启动参数、并行方式、精度和六步采样都不变。`start.sh` 在服务启动前向 stdout 打印评测环境的芯片数、每颗芯片的核数和显存。这段日志只读设备属性，在服务监听端口之前跑完，不进计时窗口，也不参与任何计算。

## 本版改动

只改 `start.sh`，相对 n5 新增 33 行、改动 1 行。

1. 新增 H3_PROBE 段，位于 `export PYTORCH_NPU_ALLOC_CONF` 之后、加载源码之前。依次打印 `torch_npu.npu.device_count()`、四个可见设备环境变量、每颗芯片的名称与显存、`get_device_properties(0)` 全部字段、triton 的 `num_aicore` 与 `num_vectorcore`，以及 `npu-smi info -m` 列出的全部卡和逐卡 `npu-smi info -t board`。
2. 日志失败不影响启动。Python 段以 `|| echo` 兜底，两条 `npu-smi` 命令以 `|| true` 兜底。
3. 改动的 1 行是 `candidate-source.zip` 的整包摘要，从 `f87b697a…` 变为 `3b0d3eb3…`，原因是重新打包后 zip 内的时间戳变了。包内 5 个文件的 SHA-256 与 n5 完全相同，见 [source-launcher-receipt.json](source-launcher-receipt.json)。

## 方法

以下说明与 n5 相同，本版没有改动任何一项。

使用 vLLM-Omni 加载赛方指定的 MiniMax-H3-Image 原始权重。服务保留原始模型精度，按公开样例每次生成一张 4096×4096 PNG。采用两路张量并行，关闭 AdaLN 投影缓存，保留模型原有六步采样。在单请求、序列对齐的双芯片分支，输出投影和 FC2 以 BF16 矩乘融合 reduce-scatter。各芯片按全局位置索引处理自己一半的残差、门控及调制。相邻去噪层之间保留分片。第 0 层从全序列开始，第 1 至 49 层先在本地处理半序列，在 QKV 投影处收集输入。每层注意力仍可访问全部有效位置，最后一层结束后恢复全序列。分片路径的 QKV 投影使用 AIV 融合 all-gather 和 BF16 矩乘。FC1 使用 AIV 的 npu_all_gather_base_mm 融合收集和 BF16 矩乘，保留原始 K 维及输出形状。稠密注意力在有效前缀上计算，覆盖全部有效 K/V。注意力直接输出 BSND 布局，减少输出重排。对支持的输入，保留 Q/K 的原生归一化，把旋转位置编码与连续排列合并执行。旋转部分以 FP32 运算并回写 BF16，非旋转通道直接复制。按有效长度约束注意力的 K/V，保留全部查询。在首次前向将 fc1、fc2、out_proj、qkv_proj 的官方 BF16 权重按原张量形状重排为 NZ。各秩读取官方分片后，按层检查 dtype、形状与格式，仅对 ND 权重调用 npu_format_cast 转成格式 29，原有 NZ 权重直接使用。此过程保留 BF16 数值，恢复进程即可从原权重重建内存布局。同一去噪步的各层共享一次 FP32 SiLU 按原式转回 BF16 的结果，每步重新计算。VAE 每批最多解码 32 个图块。VAE 的 RMS 归一化保留 FP32 计算。

双芯片原始 BF16 权重，通信融合改变归约顺序，逐题辅助评测与并发回放均来自该版本。

[vLLM 序列并行](https://github.com/vllm-project/vllm/blob/main/vllm/compilation/passes/fusion/sequence_parallelism.py) · [昇腾 AllGatherMatmul](https://github.com/Ascend/op-plugin/blob/master/docs/zh/custom_APIs/torch_npu/torch_npu-npu_all_gather_base_mm.md) · [vLLM-Omni 稠密注意力 PR](https://github.com/vllm-project/vllm-omni/pull/11929)

## 精度、配置与生效范围

本版采用 BF16 主干张量，保持原始模型的有效计算和采样顺序。投影沿用 BF16 权重及输入，归约遵循设备算子精度设置。稠密 FIA 采用 `inner_precise=0`、`sparse_mode=0`。VAE 分块沿用解码器原始张量类型，最终图像按原始接口编码为无损 PNG。启动器限制离线加载，显存分配采用 `expandable_segments:True`。推理以 eager 模式运行，主干与文本编码各采用两路并行，USP 为 1。

| 配置项 | 本次取值 | 用途与作用范围 |
|---|---|---|
| `H3_VAE_TILE_BATCH` | `32` | 单张图片的 VAE 解码批次上限，单位为图块 |
| `H3_VAE_FP32_RMS` | `1` | VAE RMSNorm 的 FP32 归一化路径，1 开启、0 关闭 |
| `H3_PREFIX_FIA_BNSD` | `1` | 单请求稠密注意力的有效 K/V 前缀路径，1 开启、0 关闭 |
| `H3_IMAGE_TP2_ROW` | `fused` | 去噪主干的输出投影和 FC2，fused 使用两路矩乘与通信融合 |
| `H3_FIA_DIRECT_BSND` | `1` | 稠密注意力输出布局，1 直接产生 BSND、0 走常规重排 |
| `H3_FIA_TILE_ROWS` | `0` | 通用注意力打包的每块行数，0 关闭该通用分块路径 |
| `H3_STEP_SILU` | `1` | 同一去噪步内各层共享时间嵌入激活结果，1 开启、0 关闭 |

## 启动与复现

```bash
sha256sum -c SHA256SUMS
bash start.sh --model-dir /home/model_weights/MiniMax-H3-Image
```

评测器可以传入实际权重目录。服务模型名为 `MiniMaxAI/MiniMax-H3-Image`，端点为 `http://127.0.0.1:18089/v1/images/generations`。[Dockerfile](Dockerfile) 固定官方镜像摘要 `quay.io/ascend/vllm-omni@sha256:6ee744c8…`，只把 `start.sh` 和 `candidate-source.zip` 复制到 `/usr/local/bin/`。全部交付文件见[交付清单](交付清单.md)。

## A3 性能自测

测量环境是 CANNLab 的昇腾 A3 容器：Ascend910_9362，容器内 2 颗芯片，每颗 20 个 cube 核、40 个 vector 核、61 GiB 显存。运行环境取自官方镜像，权重放在本地盘。本版启动日志原文见 [evidence/h3-probe.log](evidence/h3-probe.log)。

| 负载 | 实测耗时 |
|---|---:|
| 冷启动到 `/v1/models` 可用 | 200.9 秒 |
| 公开两题，各重复 2 次，逐题 HTTP 中位数之和 | 41.847977 秒 |
| 公开两题交替，15 请求、并发 5，0 错误 | 303.359890 秒 |
| 上游 AIPerf 0.14.0，2 请求、并发 1 | 39.841350 秒 |

首次暖机单列。HTTP 测量从发出请求计到读完响应体。15 张图的 PNG 摘要按题目只有两种，同一题的输出逐字节一致。[两题明细](evidence/pair.json) · [逐请求明细](evidence/requests.jsonl) · [汇总](evidence/load.json) · [原图摘要](evidence/images.sha256)。AIPerf 先跑一轮相同的 2 个请求暖机，第二轮的原始 JSON 逐字节保存为 [benchmark.output](benchmark.output)。两张返回图的 SHA-256 与上面两题相同，客户端命令、日志与摘要在 [evidence/aiperf](evidence/aiperf/)。全量性能、有效性与排名以平台结果为准。

## 同题质量

两题输出 PNG 的 SHA-256 与 n5 自测原图相同：老街 `dc9943d1…`，珊瑚礁 `f8823338…`。图像字节没变，n5 记录的辅助 ChineseCLIP 余弦相似度原样适用。

| 样本 | n5 本地原始基线 | n5 与本版 |
|---|---:|---:|
| 老街 | 0.472261 | 0.481466 |
| 珊瑚礁 | 0.450276 | 0.450104 |

辅助评分模型为 `OFA-Sys/chinese-clip-vit-base-patch16`，修订 `f4a64596bbcf9a2a94591b74b9dc39b2e4e77e3e`。官方 CLIPScore 和 0.375 资格线由平台指定的评测执行。
