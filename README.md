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
| **自研 Ascend C 三核调制全家桶（`h3_mod_v2` / `h3_gate_mod` / `h3_gate`）** | Triton M0 `1.135 / 1.720 / 0.807 ms`；M4 `0.476 / 0.816–0.902 / 0.486 ms` | **`0.466–0.467 / 0.750–0.751 / 0.458–0.459 ms`**（vs M0 **2.43× / 2.29× / 1.76×**；vs M4 **1.02× / 1.09–1.20× / 1.06×**）；`msprof op` **`463.8 / 748.8 / 419.1 µs`**（`h3_gate` 有效 HBM 带宽 **`~1.27 TB/s`**），`gate` 逐位全等且 `mod` FP64 误差 `0.001658` | 单 Die `Ascend910_9362`（40 AIV）10 轮 AB/BA 双种子（`T=16528`，`h3_contiguous`）+ `msprof op` 5 轮实测（[evidence/ascendc_3kernel_e2e_ascend910_9362/](evidence/ascendc_3kernel_e2e_ascend910_9362/)） |
| **Ascend C 三核 TP2 4K 端到端验证（`VLLM_OMNI_NPU_MODULATION_ASCENDC=1`）** | Triton M4 稳态 `21.68 s`（warmup `40.70 s`），ChineseCLIP `0.4830` | **900/900** 次调制调用全命中 Ascend C，耗时 **`21.67–21.68 s`**（与 M4 持平且免调制 JIT），跨运行 RGB SHA-256 **逐位一致**（`8739ab8d1cf7`），vs M4 `PSNR 19.40 dB / SSIM 0.800 / corr256 0.962`，ChineseCLIP **`0.4860`** | 双 Die `Ascend910_9362` TP2 纯 BF16 `zh4k-001`（4096×4096，6 步）实测（[e2e_ascendc_ab.json](evidence/ascendc_3kernel_e2e_ascend910_9362/e2e_ascendc_ab.json) · [对比图](evidence/ascendc_3kernel_e2e_ascend910_9362/zh4k-001_triton_vs_ascendc.jpg)） |
| **同提示词 4K 端到端对比 & 15 图回归（纯 BF16，Laser OFF）** | Baseline `25.93 / 26.33 s`（含 PIL PNG `6.2–6.8 s`） | Optimized **`18.82 / 18.76 s`（1.38–1.40×）**；15 题总耗时 **`285.41 s`**（均值 `18.90 s`，P95 `18.95 s`，**0 错误**，15/15 逐像素一致），ChineseCLIP **`0.4736 / 0.4477`**（远高于 0.375），峰值显存 **`46.87 GiB/Die`** | 双 Die `Ascend910_9362` `torchrun` 直调真权重实测（[evidence/p0_2_p1_ascend910_9362/](evidence/p0_2_p1_ascend910_9362/)） |
| **4K Image VAE 解码** | `590.0 ms`（batch=32） | **`356.4 ms`（1.65× 加速）**，224-tile 单遍全解 + 异步锁页 D2H | 双 Die 910C 真权重实测（`max_diff=0.00358`） |
| **硬件 Roofline 与存储上限** | 估算 270–390 TFLOPS | 实测单 Die BF16 GEMM 峰值 **232–248 TFLOPS**（H3 4×GEMM 已跑 **236.7 TFLOPS**）；sfsturbo NFS 读盘封顶 **600 MB/s**（1/6/8 线程持平） | Model Agent / CANNLab `Ascend910_9362` 真机实测 |

## 仓库结构

```text
minimax-h3-ascend-a3/
├── baselines/n5-probe/           # 唯一通过 15 请求并发 5 零错误验收的稳定基线（含 SHA256SUMS、candidate-source.zip 与真机证据）
├── ascendc/                      # 昇腾 A3 手写 Ascend C 算子（核心独立自研部分）
│   ├── DESIGN.md                 # 算子 Roofline 动机、UB 预算、工具链硬边界、三核设计与端到端实测
│   ├── src/
│   │   ├── h3_mod.cpp            # v1: rms_norm_indexed_scale_shift（标量均值基线版）
│   │   ├── h3_mod_v2.cpp         # v2: rms_norm_indexed_scale_shift（矢量流水同步修复，去 PIPE_ALL）
│   │   ├── h3_gate_mod.cpp       # indexed_gate_rms_norm_scale_shift（单活跃索引 FP32 缓存 + 四队列双缓冲 + MTE2 预取）
│   │   ├── h3_gate.cpp           # indexed_gate（FP32 预转 gate 常驻 UB + 三队列双缓冲）
│   │   ├── build.sh / build_all.sh  # bisheng / ccec (dav-c220-vec) 单核与三核全家桶构建脚本
│   └── results/measured.txt      # 早期 Ascend910_9362 性能与 FP64 精度对比记录
├── evidence/                     # Ascend910_9362 真机证据包（微基准 AB/BA、msprof op、4K 端到端与对比图）
│   ├── p0_1_ascend910_9362/      # v1 单核 AB/BA + msprof op
│   ├── p0_2_p1_ascend910_9362/   # 4K 端到端对比与 15 图全量回归
│   └── ascendc_3kernel_e2e_ascend910_9362/  # 三核全家桶 AB/BA、msprof op 与 TP2 4K 端到端实测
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

### 2. 手写 Ascend C 调制算子全家桶（[ascendc/src/](ascendc/src/)）
- **问题**：上游默认 Triton 调制核（MODE=0）每行 token 都回 GM 重读 `gate/scale/shift[idx[t]]`，实测带宽仅 `0.31–0.67 TB/s`。
- **三核重写与架构要点**（由 [build_all.sh](ascendc/src/build_all.sh) 各自编译为独立 `.so`）：
  1. [`h3_mod_v2.cpp`](ascendc/src/h3_mod_v2.cpp)（`rms_norm_indexed_scale_shift`）：定位并修复早期矢量归约故障——`ReduceSum` 前显式 `Duplicate(red_, 0.0f, 8)` 清零闲置通道，将内循环 4 次 `PipeBarrier<PIPE_ALL>()` 替换为定向 `PipeBarrier<PIPE_V>()` + `V_S`/`S_V` 握手，保持 depth-2 双缓冲跨行重叠，并用精确 `Sqrt + Div` 替代误差较大的硬件 `Rsqrt`。
  2. [`h3_gate_mod.cpp`](ascendc/src/h3_gate_mod.cpp)（`indexed_gate_rms_norm_scale_shift`）：只把当前活跃索引 `curSel` 的 `gate` / `1+scale` / `shift` 常驻 FP32 UB（`63 KB`）+ BF16 `weight`（`10.5 KB`），仅在索引切换时重载；4 条 VECIN/VECOUT 队列全开 depth-2 双缓冲并显式 MTE2 预取下一行（总 UB **`182.6 KB < 192 KB`**）。
  3. [`h3_gate.cpp`](ascendc/src/h3_gate.cpp)（`indexed_gate`）：开核一次性预转 `gate[0..M-1]` 至 FP32 UB（`64.5 KB`）+ `x`/`other`/`out` depth-2 双缓冲（总 UB **`~176.1 KB`**），达 **`~1.27 TB/s`** 有效 HBM 带宽（`533.1 MB`）。
- **单 Die 微基准实测**（`Ascend910_9362` 40 AIV，`T=16528`，`H=5376`，`M=3`，`h3_contiguous`，10 轮 AB/BA 双种子 + `msprof op` 5 轮；数据见 [ascendc_family_abba_results.json](evidence/ascendc_3kernel_e2e_ascend910_9362/ascendc_family_abba_results.json) 与 [msprof_op_summary.txt](evidence/ascendc_3kernel_e2e_ascend910_9362/msprof_op_summary.txt)）：

| 算子 | `msprof op` 均值 | AB/BA `T=16528`（Ascend C vs M0 / M4） | AB/BA `T=4096`（vs M4） | FP64 规范精度 |
| --- | --- | --- | --- | --- |
| `rms_norm_indexed_scale_shift`（`h3_mod_v2`） | **`463.8 µs`**（`vec=94.7%`） | **`0.466–0.467 ms`** vs `1.134–1.136`（**2.43×**）/ `0.475–0.476`（**1.02×**） | **`0.121 ms`** vs `0.220–0.230`（**1.81–1.90×**） | `rel_rms = 0.001658`（Triton `0.002138–0.002139`） |
| `indexed_gate_rms_norm_scale_shift`（`h3_gate_mod`） | **`748.8 µs`**（`vec=87.9%`） | **`0.750–0.751 ms`** vs `1.719–1.721`（**2.29×**）/ `0.816–0.902`（**1.09–1.20×**） | **`0.191 ms`** vs `0.200–0.201`（**1.05×**） | `res_rms = 0.000000`，`mod_rms = 0.001658` |
| `indexed_gate`（`h3_gate`） | **`419.1 µs`**（`mte2=99.4%`） | **`0.458–0.459 ms`** vs `0.807`（**1.76×**）/ `0.485–0.487`（**1.06×**） | **`0.095–0.096 ms`** vs `0.136–0.137`（**1.42–1.44×**） | 与 Triton M4 逐位全等（`rel_rms = 0.000000`） |

- **端到端接入与 TP2 4K 验证**（[indexed_modulation.py](overlay/vllm_omni_overlay/diffusion/layers/indexed_modulation.py)，`VLLM_OMNI_NPU_MODULATION_ASCENDC=1`）：
  - 支持零拷贝带步长参数 ABI（`strideGate` / `strideSh` / `strideSc` 直接处理 `chunk(6, dim=-1)` 的 `stride=32256` 视图）。
  - 修复 `torch_npu` `TASK_QUEUE_ENABLE=1` 下的异步流竞争：裸 `ctypes` `<<<>>>` 启动通过 `torch_npu._C._npu_getCurrentRawStream(idx)` 先排空宿主任务队列再拿 `aclrtStream`，杜绝与前序 PyTorch 算子乱序。
  - 双 Die TP2 4K 真权重实测（`zh4k-001`，纯 BF16，4096×4096，6 步）：**900/900** 次调制调用命中 Ascend C（`mod_v2=300`、`gate_mod=300`、`gate=300`），耗时 **`21.67–21.68 s`**（与 Triton M4 `21.68 s` 持平，免去首次 Triton JIT 的 `40.70 s` 预热），跨运行 RGB SHA-256 逐位一致（`8739ab8d1cf7`），相对 Triton M4 `PSNR 19.40 dB` / `SSIM 0.800` / `corr256 0.962`，ChineseCLIPScore **`0.4860`**（vs Triton M4 `0.4830`）。详见 [ascendc/DESIGN.md](ascendc/DESIGN.md) 与 [双图对比](evidence/ascendc_3kernel_e2e_ascend910_9362/zh4k-001_triton_vs_ascendc.jpg)。

### 3. vLLM-Omni 无量化系统级优化（[overlay/](overlay/)）
- **显存与 AdaLN**：利用 6 步固定时间步且与输入无关的特性，支持启动预计算或 CPU offload，释放 **12.14 GiB/Die** 显存。
- **双芯通信与算子融合**：SP-TP2 下使用 `HCCL_OP_EXPANSION_MODE=AIV` 与局部 `FRACTAL_NZ`；单遍 `48+48+32` 连续分块 QKV RMSNorm + 寄存器内 RoPE + BNSD（动态 `N_TILES` 避免提示词长度切换重编译）；跨 Block 融合尾部门控与下层归一化。
- **4K VAE 与后处理**：224-tile 单遍全解（`590 ms → 356.4 ms`）+ Rank-0 P2P + 锁页异步 D2H + 16 线程无损 PNG/Base64 编码（`~230 ms → 26 ms`）。

### 4. 明确记录的未完成项与红线取舍
- **Overlay 并发 5 Bug**：`ov-fix4` 在 15 请求、并发 5 下出现 request-batch forward 返回单个 `DiffusionOutput` 的 HTTP 500；如需用于高并发服务，须先修复合批返回拆分并通过 15 并发 5 零错误门槛。
- **MC2 芯片兼容**：`aclnnMatmulAllReduce` 在 `Ascend910_9362` 可用但在 `ascend910_93` 报 `EZ1009`，回退路径必须同步还原权重格式。
- **Laser Attention 未合入**：虽然微基准快 1.38× 且均方误差更小，但底层 MindIE-SD 算子会将 V 强转 FP16（触碰「保留原始计算精度」规则边界）且额外占用 ~480 MiB 触发 61.27 GiB 单卡 OOM，因此仅保留在 `patches/laser_attention_exp/` 作为实验参考。

## 快速运行（昇腾 A3 + CANN 9.2.1）

### 编译并验证 Ascend C 调制核（三核全家桶）
```bash
cd ascendc/src
bash build_all.sh          # 编译 libh3mod.so / libh3mod_v2.so / libh3gatemod.so / libh3gate.so 至 ../build
python3 ../../benchmarks/t_mod.py
python3 ../../benchmarks/acc.py
# 在 overlay 端到端推理中启用 Ascend C 三核全家桶：
# VLLM_OMNI_NPU_MODULATION_ASCENDC=1 H3_ASCENDC_LIB_DIR=/path/to/ascendc/build bash overlay/start.sh --model-dir /home/model_weights/MiniMax-H3-Image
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
