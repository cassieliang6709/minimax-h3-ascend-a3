# MiniMax-H3-Image DiT 调制算子的 Ascend C 重写

## 1. 为什么写这个，不写别的

单图 20.2 秒，拆开是四块。前两块已经贴着硬件，后两块没有。

| 块 | 秒/张 | 现状 | 余量 |
| --- | --- | --- | --- |
| 四个矩阵乘 | 8.06 | 236.7 TFLOPS，bf16 峰值 235–238 | 0 |
| 注意力 | 9.00 | FIA 131 TFLOPS；laser 178 TFLOPS | 换算子，不重写 |
| 调制与激活 | 1.29 | 三个核只跑到可达带宽的 26%–55% | **0.72 秒/张** |
| DiT 之外 | 1.6 | VAE、文本编码、搬运、PNG | 流水线，不是算子问题 |

矩阵乘重写收益为零，这是测出来的不是猜的。注意力让 laser 去做，75% 的峰值利用率不值得自己从零写。**余量集中在调制这一层。**

## 2. 对标类型与开发原则

**内存与性能优化**。三个算子的 Python 接口、输入输出形状和数值语义全部不变，只换实现。按 skill 的分类，这类只要求计算结果与原接口一致，不要求逐位复刻中间步骤，但本项目有比赛的精度约束，所以把标准提到「与现有 Triton 实现逐位相同」。

## 3. 算子原型

三个都在 `vllm_omni/diffusion/layers/indexed_modulation.py`，已经注册成 torch 自定义算子。形状取自真实负载：`T = 16528` 个 token，`H = 5376`，调制参数 `M = 3` 行。

### 3.1 `rms_norm_indexed_scale_shift`

```
输入  x[T,H] bf16, weight[H] bf16, shift[M,H] bf16, scale[M,H] bf16, indices[T] int64, eps float
输出  out[T,H] bf16
语义  n = x.float()
      n = n * rsqrt(mean(n^2, dim=-1) + eps)
      n = (weight.float() * n).to(bf16)
      out = (n * (1 + scale[indices]) + shift[indices]).to(bf16)
```

访存下限 2 × T × H × 2 = 0.331 GiB。现在 1.1345 ms（0.313 TB/s），拷贝同样字节数要 0.2893 ms。

### 3.2 `indexed_gate_rms_norm_scale_shift`

```
输入  residual[T,H], gate[M,H], branch[T,H], weight[H], shift[M,H], scale[M,H], indices[T], eps
输出  residual_out[T,H], modulated_out[T,H]
语义  residual_out = (residual + gate[indices] * branch).to(bf16)
      然后对 residual_out 做 3.1 的归一化与仿射，得到 modulated_out
```

访存下限 4 × T × H × 2 = 0.662 GiB。现在 1.719 ms（0.414 TB/s）。

### 3.3 `indexed_gate`

```
输入  x[T,H], gate[M,H], other[T,H], indices[T]
输出  out[T,H] = (x + gate[indices] * other).to(bf16)
```

访存下限 3 × T × H × 2 = 0.497 GiB。现在 0.7982 ms（0.668 TB/s）。

## 4. 慢在哪

`SiluAndMul` 搬同样量级的字节，跑到可达带宽的 91%；三个慢的核都带 `gate[indices]` 这种按 token 行查表。调制参数一共 3 × 5376 × 2 = 32 KB，**完全放得进 192 KB 的 UB**，但现在每处理一行就回 GM 取一次对应的 scale 和 shift，访存不连续，带宽利用率掉到四分之一。

所以第一版的核心做法只有一句：**开核时把 M 行调制参数一次性读进 UB 常驻，之后只按连续大块流式读写 x。**

## 5. 分核与 Tiling

- **分核**：按 token 行切，40 个 vector 核各拿 `ceil(T / 40)` 行，尾部若干核各少一行，保证负载差不超过一行。
- **UB 预算**：常驻 `weight[H]` 加 `scale[M,H]`、`shift[M,H]`、`gate[M,H]` 共 `(1 + 3M) × H × 2` 字节；M=3 时是 107 KB。剩下约 80 KB 给双缓冲的行块，一块放 `H × 2 = 10.5 KB`，可以一次搬 3 行并开双缓冲。
- **归约精度**：bf16 的平方和升到 fp32 累加再 `rsqrt`，与现有实现一致。硬件 `Rsqrt` 相对误差约 1.9e-3，精度要求高的地方保留 `Sqrt + Div`，先按 `Sqrt + Div` 写，确认逐位相同后再试 `Rsqrt` 看能不能过。
- **对齐**：`H = 5376`，bf16 下一行 10752 字节，是 512 的整数倍（10752 = 512 × 21），GM 访问天然对齐，不需要补齐。
- **tilingKey**：三个算子各自独立注册，不动任何现有 key。

## 6. 四维验收标准

| 维度 | 标准 |
| --- | --- |
| 功能 | T ∈ {1, 2, 40, 41, 16431, 16528}，M ∈ {1, 3}，覆盖尾块不整除与单行两种边界 |
| 精度 | 与现有 Triton 实现**逐位相同**（bf16 全等）。做不到时退而要求相对 RMS 误差 ≤ 1e-6，并记录差在哪一步 |
| 性能 | 每个核达到纯拷贝带宽的 **85% 以上**，且不劣于现有实现 |
| 内存 | 不增加额外的 GM 临时张量 |

性能判定以 `msprof op` 的 `Task Duration` 为准，不信带约 10 µs 底噪的 CPU 计时。

## 7. 怎么打包进提交

走自定义算子注册（`ops-registry-invoke`），编译成 vendor 包，和 MindIE-SD 用的是同一套机制：

1. 编译产物放进提交仓的 `ops/vendors/h3_modulation/`。
2. `start.sh` 在启动 python 之前把这个路径追加进 `ASCEND_CUSTOM_OPP_PATH`——这段管线今天为 laser 已经接好了，直接复用。CANN 只在运行时初始化前读这个变量，晚了算子会报「tiling function does not exist」。
3. 比赛规则允许「在统一的初始化和预热规则下复用与具体请求无关的编译产物」，所以预编译产物随仓库提交是合规的，不在评测时现编。
4. README 按规则写明新增的配置项与生效范围。

## 8. 动手前先排除的便宜选项

`indexed_modulation.py` 里有一条按芯片型号门控的分块路径，`VLLM_OMNI_NPU_MODULATION_TILED` 可取 1、2、4 三种实现。默认和 0 实测完全一样，说明型号判定没通过，现在跑的是慢的整行核。如果 1、2、4 里有一个本身就能跑到 85% 带宽，那就不用写 Ascend C，直接在 `start.sh` 里设这个变量。**这个测试先做，结果写进第 9 节。**

## 9. 实测记录

### 9.1 工具链（2026-12-16）

容器里 `bisheng`、`ccec`、`kernel_operator.h`、`msopgen` 全在，Kernel 直调可行。全链路验过：kernel → `.so` → ctypes → PyTorch 当前流，`VADD max_abs 0.0 bit_identical True`。

四条硬边界：

1. 加 `-std=c++17`，否则 CANN 9.2.1 的 kernel 头报 40 个 error。
2. launcher 和 kernel 必须同一个编译单元，`GM_ADDR` 与 `<<<>>>` 都来自 cce 前端。
3. 一个 `.so` 只能有一个 kernel 源文件，否则 `duplicate symbol: g_tilingKey`。
4. 纯矢量核编 `--cce-aicore-arch=dav-c220-vec`。编成混核的 `dav-c220` 时 `GetBlockIdx` / `GetBlockNum` 语义不同，单核能过、多核偏移越界报 `aicore exception`。

### 9.2 `rms_norm_indexed_scale_shift`

源码 `src/h3_mod.cpp`，构建 `src/build.sh`，数据 `results/measured.txt`。

| | 耗时（T=16528） | 对 fp64 的相对 RMS 误差 |
| --- | --- | --- |
| 上游 Triton 默认 | 1.1368 ms | 0.0021353 |
| 上游 Triton 模式 4 | 0.4972 ms | — |
| 本核 | **0.4774 ms** | **0.0016568** |

快 2.38 倍且更准。差异元素 1719 万个，本核更接近真值 16,645,632 次，上游 366 次。原因是上游用硬件 `Rsqrt`（相对误差约 1.9e-3），本核用精确 `Sqrt + Div`；0.0016568 就是 bf16 的舍入下限。

形状覆盖 T = 16528 / 16431 / 41 / 1 全部通过。

### 9.3 验收标准的修订

第 6 节原定「与现有 Triton 实现逐位相同」。实测推翻了这条：上游自己的四种分块模式之间就不逐位相同（模式 2、4 与整行核在归一化核上差 bf16 一个 ULP 量级），而且上游默认实现的精度本身低于 bf16 下限。逐位复刻一个精度更差的实现没有意义。

改用可测的标准，和验 laser、验模式 4 用的是同一套：

1. 对 fp64 参考的整体相对 RMS 误差不高于被替换实现。
2. 在取值不同的元素上，更接近精确值的次数不少于被替换实现。
3. 形状覆盖 T = 16528 / 16431 / 41 / 1。

### 9.4 没做成的

把均值、加 eps、开方从标量流水挪到矢量流水，每行全流水冲刷从 4 次降到 1 次，实测 0.4997 → 0.4573 ms，但结果错（最大误差 36）。二分确认是这段改动本身，权重 fp32 缓存无辜。换 `PIPE_V` 屏障、`PIPE_ALL` 屏障、挪开手动事件号都没修好。收益 3%–9%，发布构建走已验证的标量路径（`build.sh` 默认 `-DH3_SCALAR_MEAN`）。
