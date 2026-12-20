# MiniMax-H3-Image Ascend A3 Inference Optimization

昇腾 Atlas 800T A3（双 Die `Ascend910_9362`，CANN 9.2.1）上的 **MiniMax-H3-Image（4096×4096，6 步去噪，纯 BF16 无量化）** 推理性能优化、Roofline 硬件摸底、自研 Ascend C 算子与排障实录。

> **口径声明**：本仓库严格区分「官方评测成绩」「开发机/CANNLab 双 Die 端到端实测」与「单 Die 算子微基准」，不混用不同口径的数字；所有模型权重均不包含在本仓库中。

## 核心结论速览

| 维度 | 基线 | 实测结果 | 测量口径与状态 |
| --- | --- | --- | --- |
| **官方平台有效成绩（N5）** | 官方容器基线 | **49.644 分**，15 张并发 5 耗时 **302.13 s**（20.14 s/张），CLIPScore **0.3918** | 赛方 A3 官方评测（唯一有效提交） |
| **开发机双 Die 端到端（N8–N11）** | 20.14 s/张 | 单张 **18.40 s**（B=1）/ **18.21 s/图**（B=3），峰值显存 **49.00 GiB/Die** | 双 Die `Ascend910_9362` 真权重端到端实测 |
| **N14 overlay 热跑（含 AdaLN offload）** | 20.14 s/张 | 单张热跑 **16.3–16.7 s**，省 **12.14 GiB/Die** 显存 | CANNLab A3 实测；**已知问题**：并发 5 下 request-batch forward 存在返回单个 `DiffusionOutput` 的 HTTP 500 bug，尚未用于平台提交 |
| **自研 Ascend C 调制核（`h3_mod.cpp`）** | Triton MODE=0 `1.127 ms` / MODE=4 `0.491 ms` | **`0.475 ms`（2.37× vs MODE=0，1.03× vs MODE=4；`T=4096` 上 2.02× vs MODE=4）**，`msprof op` 实测 `Task Duration=469.1 µs`，`aiv_vec_ratio=92.1%`，规范 FP64 误差 `0.001659` | 单 Die `Ascend910_9362` CANN 9.2.1 10 轮 AB/BA 双种子 × 11 形状 + `msprof op` 实测（[evidence/p0_1_ascend910_9362/](evidence/p0_1_ascend910_9362/)） |
| **同提示词 4K 端到端对比 & 15 图回归（纯 BF16，Laser OFF）** | Baseline `25.93 / 26.33 s`（含 PIL PNG `6.2–6.8 s`） | Optimized **`18.82 / 18.76 s`（1.38–1.40×）**；15 题总耗时 **`285.41 s`**（均值 `18.90 s`，P95 `18.95 s`，**0 错误**，15/15 逐像素一致），ChineseCLIP **`0.4736 / 0.4477`**（远高于 0.375），峰值显存 **`46.87 GiB/Die`** | 双 Die `Ascend910_9362` `torchrun` 直调真权重实测（[evidence/p0_2_p1_ascend910_9362/](evidence/p0_2_p1_ascend910_9362/)） |
| **4K Image VAE 解码** | `590.0 ms`（batch=32） | **`356.4 ms`（1.65× 加速）**，224-tile 单遍全解 + 异步锁页 D2H | 双 Die 910C 真权重实测（`max_diff=0.00358`） |
| **硬件 Roofline 与存储上限** | 估算 270–390 TFLOPS | 实测单 Die BF16 GEMM 峰值 **232–248 TFLOPS**（H3 4×GEMM 已跑 **236.7 TFLOPS**）；sfsturbo NFS 读盘封顶 **600 MB/s**（1/6/8 线程持平） | Model Agent / CANNLab `Ascend910_9362` 真机实测 |

## 仓库结构

```text
minimax-h3-ascend-a3/
├── baselines/n5-probe/           # 唯一通过 15 请求并发 5 零错误验收的稳定基线（含 SHA256SUMS、candidate-source.zip 与真机证据）
├── ascendc/                      # 昇腾 A3 手写 Ascend C 算子（核心独立自研部分）
│   ├── DESIGN.md                 # 算子 Roofline 动机、UB 预算、工具链硬边界与实测结论
│   ├── src/h3_mod.cpp            # rms_norm_indexed_scale_shift（UB 常驻调制表 + 精确 Sqrt/Div）
│   ├── src/build.sh              # bisheng / ccec (dav-c220-vec) 编译构建脚本
│   └── results/measured.txt      # Ascend910_9362 真机性能与 FP64 精度对比记录
├── overlay/                      # vLLM-Omni 昇腾 A3 无量化优化补丁包（N14.3）
│   ├── start.sh                  # 容器启动入口（自动探测 Die 数、环境变量 A/B 开关）
│   ├── build_overlay.py          # overlay 生成与同步脚本
│   ├── h3_dp_proxy.py            # ≥4 Die 可选 DP×TP2 异步反代
│   └── vllm_omni_overlay/        # 11 个无量化补丁模块（DiT / Attention / Mod / VAE / TE / PNG）
├── patches/
│   ├── vllm_omni_core.patch      # 针对 vLLM-Omni 主干仓库的 13 文件干净 git diff
│   └── laser_attention_exp/      # MindIE-SD laser attention 实验补丁（因 V→FP16 合规红线与 330 MiB 显存余量未上线）
├── benchmarks/                   # 硬件摸底、NFS 读盘、算子精度与性能压测脚本
│   ├── peak_bench.py             # 单 Die BF16 GEMM 与 FIA 峰值实测
│   ├── 01_nfs_read.sh            # 1/6/8 线程 NFS 冷读与页缓存二读测试
│   ├── gemm_shapes.py            # H3 DiT 4 组真实形状矩阵乘实测
│   ├── bench_elementwise.py      # 逐元素与调制带宽测算
│   ├── laser_vs_fia.py           # Laser vs FIA 耗时与 FP32 参考误差对比
│   ├── t_mod.py / t_mod2.py / acc.py / parity.py  # Ascend C 核与 Triton 精度/性能测试
│   └── a3_ab_sweep.py / bench_n12_a3.py           # 端到端与分模块 A/B 压测
└── docs/
    ├── experiments.csv           # 完整实测实验台账
    └── roofline_and_lessons.md   # Roofline 物理下限、10 次平台评测复盘与踩坑指南
```

## 关键工程工作

### 1. Roofline 摸底：先算物理下限，避免盲目优化
- 用 [peak_bench.py](benchmarks/peak_bench.py) 和 [gemm_shapes.py](benchmarks/gemm_shapes.py) 实测单 Die 20-Cube 真实可达峰值为 **232–248 TFLOPS**；H3 DiT 的 4 组线性层已跑到 **236.7 TFLOPS**（8.0 s/图），几乎无重写余量。
- 单图 6.13 PFLOP 在双 Die 20-Cube 下的理论物理下限为 **13.21 s/张**。剩余可压空间集中在 **注意力（8.9–9.0 s，仅 ~56% 峰值）** 与 **调制/逐元素带宽及流水（~1.3–2.0 s）**。
- 用 [01_nfs_read.sh](benchmarks/01_nfs_read.sh) 实测云盘权重目录冷读速度：1 线程 `597.7 MB/s`、6 线程 `602.6 MB/s`、8 线程 `598.0 MB/s`，证伪「多线程预读加速冷启动」，确认冷启动只能靠**少读**（裁剪未使用分片 + 卸载 AdaLN 权重）。

### 2. 手写 Ascend C 调制算子（[ascendc/src/h3_mod.cpp](ascendc/src/h3_mod.cpp)）
- **问题**：上游 Triton `rms_norm_indexed_scale_shift` 每行 token 都要从 GM 重新读取 `scale[idx[t]]` 和 `shift[idx[t]]`，导致实测带宽仅 `0.313 TB/s`（约可达带宽的 26%）。
- **做法**：由于 `M=3, H=5376` 的 BF16 调制表仅占 32 KB，开核时直接常驻 192 KB UB，随后按 40 Vector 核均分 token 行做连续双缓冲流式读写；归约使用精确 `Sqrt + Div` 替代误差较大的硬件 `Rsqrt`。
- **结果**：单核耗时由 `1.1368 ms` 降至 **`0.4774 ms`（2.38× 加速）**，对 FP64 参考的相对 RMS 误差由 `0.002135` 降至 **`0.001657`**。详见 [ascendc/DESIGN.md](ascendc/DESIGN.md)。

### 3. vLLM-Omni 无量化系统级优化（[overlay/](overlay/)）
- **显存与 AdaLN**：利用 6 步固定时间步且与输入无关的特性，支持启动预计算或 CPU offload，释放 **12.14 GiB/Die** 显存。
- **双芯通信与算子融合**：SP-TP2 下使用 `HCCL_OP_EXPANSION_MODE=AIV` 与局部 `FRACTAL_NZ`；单遍 `48+48+32` 连续分块 QKV RMSNorm + 寄存器内 RoPE + BNSD（动态 `N_TILES` 避免提示词长度切换重编译）；跨 Block 融合尾部门控与下层归一化。
- **4K VAE 与后处理**：224-tile 单遍全解（`590 ms → 356.4 ms`）+ Rank-0 P2P + 锁页异步 D2H + 16 线程无损 PNG/Base64 编码（`~230 ms → 26 ms`）。

### 4. 明确记录的未完成项与红线取舍
- **Overlay 并发 5 Bug**：`ov-fix4` 在 15 请求、并发 5 下出现 request-batch forward 返回单个 `DiffusionOutput` 的 HTTP 500；如需用于高并发服务，须先修复合批返回拆分并通过 15 并发 5 零错误门槛。
- **MC2 芯片兼容**：`aclnnMatmulAllReduce` 在 `Ascend910_9362` 可用但在 `ascend910_93` 报 `EZ1009`，回退路径必须同步还原权重格式。
- **Laser Attention 未合入**：虽然微基准快 1.38× 且均方误差更小，但底层 MindIE-SD 算子会将 V 强转 FP16（触碰「保留原始计算精度」规则边界）且额外占用 ~480 MiB 触发 61.27 GiB 单卡 OOM，因此仅保留在 `patches/laser_attention_exp/` 作为实验参考。

## 快速运行（昇腾 A3 + CANN 9.2.1）

### 编译并验证 Ascend C 调制核
```bash
cd ascendc/src
bash build.sh
python3 ../../benchmarks/t_mod.py
python3 ../../benchmarks/acc.py
```

### 运行 Roofline 与存储基准
```bash
python3 benchmarks/peak_bench.py
python3 benchmarks/gemm_shapes.py
bash benchmarks/01_nfs_read.sh /home/model_weights/MiniMax-H3-Image
```

### 启动稳定基线（推荐：已通过 15 并发 5 零错误验收）
```bash
cd baselines/n5-probe
sha256sum -c SHA256SUMS
bash start.sh --model-dir /home/model_weights/MiniMax-H3-Image
```

### 启动 vLLM-Omni Overlay 服务（默认 `H3_MAX_NUM_SEQS=1` 安全模式）
```bash
cd overlay
bash start.sh --model-dir /home/model_weights/MiniMax-H3-Image
# 实验性合批模式（注意：当前并发 5 存在返回单个 DiffusionOutput 的已知 bug）：
# H3_MAX_NUM_SEQS=3 bash start.sh --model-dir /home/model_weights/MiniMax-H3-Image
```

## 许可证与归属

本项目以 [Apache License 2.0](LICENSE) 发布，第三方代码归属与模型权重声明见 [NOTICE](NOTICE)。
