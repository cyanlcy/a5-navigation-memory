# When Does Code Self-Improvement Actually Work? (CSC5051 Track A5: RSI-Exam)

> **CUHK-Shenzhen `CSC5051: Natural Language Processing` (Fall 2026) — Final Project (Track A5: RSI-Exam)**  
> **Team**: Canyang Liang (`226040511`), Mingyu Gao (`226040601`), Yiyang Wei (`226020358`)  
> **Live Video & Interactive Demo**: [https://cyanlcy.github.io/a5-navigation-memory/](https://cyanlcy.github.io/a5-navigation-memory/)

### English Executive Summary

- **Research Question**: Under completely frozen vision and language weights in AI2-THOR (12 development rooms / 120 tasks; 14 unseen hidden rooms / 120 tasks scored once inside a network-disabled `chroot + libseccomp` container), when does iterative Python controller editing genuinely transfer to unseen rooms rather than overfitting seen layouts?
- **Headline Results (2,460 Sealed Proposals + 80 Paired Transfer Trials)**:
  - **Scale Phase Transition (Qwen3 `1.7B → 30B-A3B-FP8`, starter `v0 = 61/120`)**: Score-only iteration (Arm B) beats equal-budget independent rewriting (Arm A) only at **30B** (**61.4 vs. 57.8 / 120**, **+3.00 pp**, 14-room cluster-bootstrap 95% CI `[+1.50, +4.44]`; **4/5** seeds beat `v0`; 4× lower cost per win than 4B). On Seed 47, 30B Arm B synthesizes a displacement-aware formula solving **21/30** paired-endpoint tasks (mean `5.4/30`), whereas 4B regresses to `59/120` (`0/30` pairs).
  - **Four-Family ~30B Horizontal Comparison (Study 5.5, all FP8, Arms A/B/D)**: Optimal feedback protocols interact strongly with model family—**GLM-4-32B-FP8** jumps to **61.4/120** under room-holdout gating Arm D (**+2.50 pp** over Arm A, 95% CI `[+1.43, +3.55]`; peak seed `D101 = 68/120`), **Mistral-Small-24B-FP8** rises monotonically (`59.6 → 60.6 → 61.0`, peak `D101 = 66/120`), and **Gemma-3-27B-FP8** stays flat (`60.0 / 60.2 / 59.8`, `0/15` wins). Yet **no family's mean exceeds `v0` (61) by more than +0.33 pp**, and high single-seed scores (`68/120`, `66/120`) still solve **0/30** endpoint pairs via image-side heuristics.
  - **Failure Trace & Transfer Bottleneck**: Replaying `4B B47` in hidden `FloorPlan22` proves Round 7 fixes Microwave while breaking Stool in the same room (2×2 reversion restores `61/120`). Across 80 paired `30B → 4B` guide-transfer trials on 16 new rooms, `19/20` mentor guides pass format checks yet `0/20` pass the mentor's calibration gate (`0/40` net student wins).
- **One-Command Offline Reproduction (Zero GPU, Pure Python 3.9+ stdlib, <5 s)**:
  ```sh
  python3 experiment5/src/analyze_exp5.py           # Reproduce full multi-scale, protocol, & 4-family ~30B tables
  python3 experiment3/src/replay_trace.py --run B47 # Replay FloorPlan22 failure trace in isolated sandbox
  ```

---

## 中文详细说明：AI 能学会自己修好机器人的“视觉记忆”吗？

> **香港中文大学（深圳）`CSC5051: Natural Language Processing` 期末项目（Track A5: 密封评测下的自我改进 / RSI-Exam）**

想象一个家用机器人：它在房间里路过看到了一台笔记本电脑，转身走到了房间另一头，现在看不见它了。机器人手里只有**两张以前拍下的老照片**（附带拍照时自己的站位和朝向），以及几个固定不动的视觉小工具（用 CLIP 看图匹配，用 Qwen2.5-VL 找物体坐标、估距离、猜左右）。

现在问机器人一个看似简单、却暗藏空间几何陷阱的问题：**从你现在站的位置出发，该参考哪张老照片？该往左转还是往右转，才能重新看到那个物体？**

我们把这个导航任务做成了一套**防作弊、双层物理隔离、隐藏考场只考一次**的评测基准，从最轻量的“调选图权重（实验一）”一路推进到“选规则（实验二）→ 写 Python 代码（实验三）→ 写自然语言口诀迁移（实验四）→ 四档模型尺度与协议大扩展（实验五）”，系统检验：**把模型放进“看反馈 → 改策略/代码 → 在沙盒重考”的循环里，它到底能不能越改越好？**

---

### 核心结论速览

1. **早期搜索（实验一 & 二）先划清了边界与捷径陷阱**：
   - 在**实验一（原地转身选老照片）**中，迭代反馈组与独立尝试组在 28 个隐藏新房间打平（60.7% vs 61.3%），均未超过“固定左右各看一张”的结构性强基线（64.3%）。
   - 在**实验二（真实走动后的 25 种决策规则搜索）**中，带反馈迭代在早期预算（第 3 轮）显著更快找到好规则（领先 **+5.67 个百分点**），但到第 12 轮两组收敛到同一水平（83.4 vs 83.6 / 120）；更关键的是，我们发现一条利用“双目标必在两侧”路线结构的固定规则 `E (clip/pair)` 零视觉调用就能拿 **88/120**——这直接催生了实验三的**反捷径四题设计**与**真实 Python 代码自改**。
2. **小模型（4B）写代码表面越改越高，一进新房间全露馅（实验三）**：给 `Qwen3-4B` 一个最简单的 5 行起始程序 `v0.py`（开发集 55/120，隐藏新房间 61/120）和 12 次修改机会，三组在开发集上全部涨分，但在 14 个从未见过的隐藏新房间里，平均分全部不如原始 5 行代码（独立重写 **59.6**、迭代留优 **59.4**、额外看错题 **58.8**）。个体修补往往是“拆东墙补西墙”（如 `B47` 第 7 轮在同一房间救回微波炉、改坏凳子）。
3. **迭代自我改进存在清晰的「模型规模相变」（实验五）**：在完全相同的提示词和 12 轮预算下，把同家族模型从 **`1.7B → 4B → 14B → 30B-A3B-FP8`** 一路放大后，**30B 首次出现统计显著的迭代优势**——迭代留优组（B）显著领先独立重写组（A）**+3.00 个百分点**（房间聚类 95% 区间 `[+1.48, +4.46]`），**4/5 个种子在隐藏新房间超越 `v0`**，并在同一个 Seed 47 上自主写出了结合位移与距离的几何公式，从 0/30 一举攻克 **21/30 对换终点题**！
4. **验证门控、起始范式与跨尺度迁移边界（实验四 & 五）**：把开发集的 12 个房间分层拆成“8 间搜索 + 4 间隐藏门控”（Arm D），能显著稳住中尺度模型 `14B`（相比 A 提升 **+0.83 pp**，过拟合缺口减半）；从针孔几何 `floor_geometry`（63/120）出发时，`14B` 能做到零过拟合精修（5/10 次超越起点，最高 65/120）。但在扩展到 10 种子、80 组配对试验的“大模型写口诀 → 4B 学生改代码”迁移中，哪怕 `30B` 导师写出了 **19/20 条高质量物理规则**，冻结的 `4B` 学生也几乎无法落地成有效代码改动（0/40 次留出集净胜）。

---

## 一键离线复现全部五个实验（无需 GPU / 无需下载模型）

在仓库根目录用 Python 3.9+ 运行以下 7 条命令（全部只依赖 Python 标准库与仓库内已保存的公开缓存与锁定记录）：

```sh
python3 experiment1/audit.py                 # 校验实验一构题覆盖、选图重放、隐藏分与换图因果诊断
python3 experiment2/audit.py                 # 校验实验二 25 规则全量重放、预算曲线(1/3/6/12)与 88/120 捷径
python3 experiment3/src/analyze_results.py   # 复现实验三主表、跨种子方差、单次成功成本与哈希校验
python3 experiment3/src/replay_trace.py      # 一键回放 B47 失败链路，并在隔离沙盒中实时重跑验证
python3 experiment4/audit.py                 # 校验实验四图像哈希、房间划分与迁移曲线
python3 experiment5/src/ceiling_audit.py     # 计算冻结视觉工具的感知天花板标尺与 4B 180 题误差归因
python3 experiment5/src/analyze_exp5.py      # 复现实验五 4 模型尺度、协议消融与 10-seed 跨尺度迁移全表
```

- 运行 `python3 experiment3/src/replay_trace.py --list` 可列出实验三全部 15 条运行链；加 `--run B11` 可查看任意一条链的代码 diff 与逐题得失；加 `--verify-all` 会在隔离的 `python3 -I -S execute.py` 子进程中实时全量重跑 120 道隐藏题并校验逐题一致。
- 所有离线计算生成的结果表分别位于 [experiment1/results/](experiment1/results)、[experiment2/results/](experiment2/results)、[experiment3/results/](experiment3/results)、[experiment4/](experiment4) 与 [experiment5/results/](experiment5/results)（[earlier-studies/](earlier-studies) 保留了实验一、二的汇总 CSV 兼容副本）。重新采样新策略或代码需要对应模型权重与 Linux GPU 环境。

---

## 五个递进研究阶段一览

| 研究阶段 | AI 被允许修改什么？ | 核心发现了什么？ | 为什么推进到下一阶段？ | 数据入口 |
| --- | --- | --- | --- | --- |
| **1. 选老照片规则** | 在 24 组权重中挑选“如何挑两张旧照”的公式 | 隐藏 28 房：独立组 **61.3%**，迭代组 **60.7%**，均未超过固定左右各一张（**64.3%**） | 原地转身没有空间位移，固定左右图过强 | [summary.csv](experiment1/results/summary.csv) |
| **2. 选决策规则** | 在 25 种人工写好的“选图+运动转向”规则中搜索 | 第 3 轮迭代显著领先 **+5.67 pp**，但第 12 轮两组收敛（**69.50%** vs **69.67%**） | 发现利用双目标必在两侧的 `88/120` 路线捷径；且仍只是选预设字母 | [budget_curve.csv](experiment2/results/budget_curve.csv) |
| **3. 写控制程序（主基准）** | 用 `Qwen3-4B` 直接改写 Python 控制器 `decide(observation, tools)` | 三组在开发集均涨分，但在 14 个隐藏新房间**均未超越 5 行起点 `v0`（61/120）** | 4B 改代码过拟合开发集，想检验“只迁移一句避坑口诀”能否泛化 | [main.csv](experiment3/results/main.csv) |
| **4. 写自然语言调试口诀** | 扔掉旧代码，只把学到的 ≤35 词“避坑指南”带给全新起点程序 | 3 种子仅 1 个有效（seed 47 使 `direct` 从 2/6 对涨到 3/6 对），未达扩展门槛 | 必须追问：是 4B 模型太小、协议太短视，还是任务本身无解？ | [transfer_curve.csv](experiment4/transfer_curve.csv) |
| **5. 规模、协议与跨尺度大扩展** | 扩大到 `1.7B / 4B / 14B / 30B-A3B-FP8` 四尺度 + 聚合诊断 `C_agg` / 房间门控 `D` + 几何起点 + 新采 16 无捷径房间 10-seed `30B→4B` 迁移 | **30B 出现显著迭代相变**（`B - A = +3.00 pp`，4/5 种子胜过 `v0`，同种子 `B47` 攻克 21/30 换终点对）；房间门控稳住 `14B`；`30B→4B` 口诀迁移仍受限于小模型执行力 | 完整闭环回答 Track A5 核心问题 | [exp5_main_matrix.csv](experiment5/results/exp5_main_matrix.csv) |

*(注：不同研究阶段之间的任务定义与计分规则逐步升级，请**在同一研究阶段内部**做方法对照。)*

---

## 实验一详解：在 24 种「挑老照片权重」里搜索，能打过固定左右看吗？

这是项目的第一站：机器人站在原地先左右环顾、再上下抬头，最后面向前方看不见目标，必须从过去拍过的照片里挑出 **2 张老照片** 交给冻结视觉模型，判断该向左还是向右转 90° 才能重新看到目标。

- **实验设置**（详见 [experiment1/protocol.md](experiment1/protocol.md)）：
  - 冻结的 `Qwen2.5-VL-7B-Instruct` 在隔离进程中分饰两角——**导航员**（只看 2 张选中老照片 + 当前图猜左右）和**优化器**（每次从 [reacquisition_methods.py](experiment1/src/reacquisition_methods.py) 定义的 24 组五维权重中挑 1 组：图文相关性、朝向覆盖、两图视觉差异、平视偏好、时间新近度）。
  - 构题覆盖与物理验证：开发集 18 间候选房成功构题 **16 间（32 题）**，隐藏集 30 间候选房成功构题 **28 间（56 题）**；全部 176 次模拟器实际 90° 转向检查 **100% 通过**（[physical_turns.csv](experiment1/dataset/hidden/physical_turns.csv)）。
  - 公平对照：3 个配对种子（`11, 29, 47`），每种子 6 次提案。**D 组（独立搜索）** 每次只看相同的先导摘要；**E 组（迭代搜索）** 额外看到历史成绩与每版至多 2 条错例。

### 隐藏新房间（28 房 / 56 题）主结果

| 条件 / 方法 | 选中配方 | 开发集 / 32 | 隐藏集 / 56 | 隐藏准确率 | 双题全对房间 / 28 |
| --- | :---: | ---: | ---: | ---: | ---: |
| 基线：`current`（只看当前图） | `current` | 17 | 28 | 50.0% | 4 |
| 基线：`recent`（最近两张） | `recent` | 17 | 27 | 48.2% | 4 |
| 基线：`clip`（CLIP 最像 + 差异图） | `clip` | 17 | 26 | 46.4% | 7 |
| **结构性强基线：`both_sides`（固定左右平视各一张）** | `both_sides` | 19 | **36** | **64.3%** | **10** |
| **D 组（独立搜索，3 种子均值）** | `I / I / E` | 22.33 | 34.33 ± 2.89 | 61.3% | 9.33 |
| **E 组（迭代 + 反馈，3 种子均值）** | `C / R / E` | 22.00 | 34.00 ± 2.65 | 60.7% | 9.33 |

- **组间差异与换图因果诊断**：隐藏集配对差 `E − D = -0.60 pp`（28 房整群 Bootstrap 95% 区间 `[-1.79, 0.00]`），两组基本打平（预算：D 组 18 次提案 / 23,451 tok，E 组 18 次提案 / 29,100 tok，见 [budget.csv](experiment1/results/budget.csv)）。在开发集 8 个 E 与 D 选图不同的样本上做**单张旧照互换因果测试**（[swaps/pairs.csv](experiment1/swaps/pairs.csv)），把 D 的照片换成 E 的选择后，**0 题变好、5 题不变、3 题反而答错**。
- **为什么进入实验二**：机器人原地不动时，“固定左右平视各看一张（`both_sides`）”已经是极强的结构基线（36/56），静态选图无法体现真实移动后的空间推理难度。

---

## 实验二详解：真实走动后的 25 种规则搜索，以及 `88/120` 捷径陷阱

实验二让机器人在房间里**真实走动一段路线**：先路过两个物体，再走到终点。因为机器人走过了物体，一部分题的正确答案会与老照片里的朝向相反（**反向题 `cross`**），另一部分仍保持一致（**一致题 `same`**）。

- **实验设置**（详见 [experiment2/protocol.md](experiment2/protocol.md)）：
  - **25 种人类写好的决策配置**（[route_rsi_methods.py](experiment2/src/route_rsi_methods.py)）：4 种选图证据（`clip / identify / locate / blend`）× 6 种转向规则（`heading / range1 / range2 / range3 / pair / fallback`），加上直接让视觉模型猜方向的 `Y (direct)`。起点为 `A (clip/heading)`。
  - **扩容与封存**：开发集 24 个房间、隐藏集 **33 个完全不重叠的新房间**；每区主表 120 题（60 反向 + 60 一致，另附完整 80 条路线共 160 题与 16 道“远处拍但不该反转”的 `far_same` 对照题）。
  - **预算曲线评测**：5 个配对种子（`11, 29, 47, 71, 101`），每种子 12 轮提案（共 60 次/组），在预算 `1, 3, 6, 12` 四个检查点统一封存最佳开发版本，再一次性考隐藏集。

### 预算扩展曲线（5 种子均值，主表满分 120 题）

| 预算（轮次） | D 组开发 / 120 | D 组隐藏 / 120 | E 组开发 / 120 | E 组隐藏 / 120 | **E − D（隐藏 pp）** | 33 房聚类 95% 区间 |
| ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| 1（起点 `A`） | 50.0 | 54.0 | 50.0 | 54.0 | 0.00 | `[0.00, 0.00]` |
| **3** | 56.2 | 61.2 | 60.8 | **68.0** | **+5.67** | **`[+2.56, +8.15]`** |
| 6 | 61.6 | 68.2 | 60.8 | 68.0 | -0.17 | `[-1.43, +0.94]` |
| **12（主比较）** | 73.2 | **83.6** *(69.67%)* | 74.8 | **83.4** *(69.50%)* | -0.17 | `[-2.20, +1.71]` |

### 关键发现：早期加速、最终收敛，以及为什么必须重做基准（进入实验三）

| 封存代表配置（隐藏 120 题） | 选图 / 规则 | 开发集 / 120 | 隐藏集 / 120 | 反向题 / 60 | 一致题 / 60 | 视觉调用数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `A`（搜索起点） | `clip / heading` | 50 | 54 | 0 | 54 | 0 |
| `Y`（VLM 直接猜左右） | `none / direct` | 59 | 60 | 29 | 31 | 120 |
| **`E`（利用路线结构的固定捷径）** | `clip / pair` | **85** *(穷举冠军)* | **88** | 41 | 47 | **0** |
| **`I`（第 12 轮最常选中的几何规则）** | `identify / range2` | 77 | **89** | 43 | 46 | 120 |

1. **带反馈迭代确实加快了早期发现**：第 3 轮时，E 组借着历史分数与错例摘要比独立组多对 6.8 题（`+5.67 pp`，95% 区间完全大于 0）；但把预算放宽到 6 轮和 12 轮后，两组都在 4/5 个种子里找到了 `I (identify/range2)`，隐藏分收敛到 `83.6` vs `83.4`（预算：D 组 25,980 tok / 592.6 s，E 组 39,007 tok / 597.8 s，[proposal_budget.csv](experiment2/results/proposal_budget.csv)）。
2. **暴露了致命的「路线结构捷径」**：因为实验二每条混合路线的两个目标保证分居两侧，固定规则 **`E (clip/pair)`** 只要“看哪张照片离终点更近就照抄它的朝向，另一张直接取反”，**完全不调用视觉大模型**就能在隐藏集拿 **88/120**（开发集穷举第一 85/120）。这说明靠选 25 个预设字母无法真正测试 AI 的代码自我改进能力——于是我们在**实验三**彻底重写了防捷径四题数据集，并把修改空间放开为**直接手写 Python 控制程序**。

---

## 实验三详解：4B 迭代改代码为什么没赢过 5 行基线？

每组使用同一冻结代码模型（`Qwen3-4B-Instruct-2507`）、5 个配对随机种子（`11, 29, 47, 71, 101`）、每种子 **12 次尝试**（每组总计 60 次生成、7,200 次开发集评测）。候选代码在干净隔离的 Python `-I -S` 沙盒中逐题执行（正式评测开启 Linux `libseccomp` 禁网 + 空目录 `chroot` + `uid 65534`），每题最多调用 2 次冻结视觉工具。选优完成后锁定全部源码哈希，在 **14 个从未见过的隐藏房间（120 题）** 上**只考一次**。

### 主结果、过拟合缺口与跨种子方差

| 对照条件 | 开发集正确数 / 120<br>（均值 ± 标准差） | 隐藏集正确数 / 120<br>（均值 ± 标准差） | 开发增益 (pp) | 隐藏增益 (pp) | 过拟合缺口 (pp)<br>（均值 ± 标准差） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 起始程序 `v0.py`（5 行） | 55.0 | **61.0** | 0.00 | 0.00 | 0.00 |
| **A. 每次从 `v0` 独立重写** | 61.4 ± 2.19 | 59.6 ± 0.55 | +5.33 | -1.17 | +6.50 ± 1.60 |
| **B. 继承最优代码 + 历轮分数** | 60.4 ± 2.88 | 59.4 ± 2.07 | +4.50 | -1.33 | +5.83 ± 0.83 |
| **C. B + 上轮修好/改坏错题样例** | 57.0 ± 1.41 | 58.8 ± 0.84 | +1.67 | -1.83 | +3.50 ± 1.49 |

- 5 种子样本方差：开发集为 `4.8 / 8.3 / 2.0`，隐藏集为 `0.3 / 4.3 / 0.7`（见 [paired_seeds.csv](experiment3/results/paired_seeds.csv)）。
- 14 个隐藏房间的配对整群 Bootstrap 95% 置信区间全部跨越 0：`B − A = -0.17 pp` (`[-2.20, +1.72]`)、`C − B = -0.50 pp` (`[-2.73, +1.73]`)、`C − A = -0.67 pp` (`[-3.17, +2.04]`)（[paired_room_intervals.csv](experiment3/results/paired_room_intervals.csv)）。

### 预算、算力开销与单次成功成本（Cost per Success）

三组严格对齐调用预算（60 次生成 / 7,200 次开发集评测），端到端耗时（wall-clock）单独汇报：

| 组别 | 调用数 | 总 Token（输入 + 输出） | 生成耗时 (s) | 合法可执行率 | 开发保留修改（单次开销） | 隐藏集胜过 `v0` | **单次隐藏集胜出成本** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 60 | 112,287 (84,420 + 27,867) | 535.3 | 35 / 60 (58.3%) | 11 次 (10,208 tok) | 0 / 5 | ∞（无胜出） |
| B | 60 | 128,857 (102,005 + 26,852) | 519.2 | 44 / 60 (73.3%) | 6 次 (21,476 tok) | 1 / 5 (`B11`: 63) | 60 次 / 128,857 tok / 519.2 s |
| C | 60 | 142,871 (117,663 + 25,208) | 478.8 | 49 / 60 (81.7%) | 5 次 (28,574 tok) | 0 / 5 | ∞（无胜出） |

可见继承代码与错例反馈把“写出能跑通的代码”的比例从 **58.3% 提高到 81.7%**、把过拟合缺口从 +6.50 pp 压低到 +3.50 pp，但 15 次完整跑完仅有 `B11` 一次在隐藏集打赢 `v0`（[cost.csv](experiment3/results/cost.csv)）。

### 经典失败案例追踪（`B47`: `r00 → r03 → r07`）

在 `B47` 第 7 轮，模型为了解决定位失败的情况，加了一条补丁：“如果 `tools.point()` 在两张老照片里都没找到物体，就直接采用视觉模型 `tools.direct()` 的左右猜测”。结果在同一个隐藏房间 **`FloorPlan22`** 里：
- **救回了一道“找微波炉”题**（`368a21a5e9da04c409`，正确答案 `left`）；
- **却同时把同一间房的“找凳子”题改坏了**（`0ae6c87fa46043d894`，正确答案 `right`）——而且这道凳子题恰恰是它自己第 3 轮修好的！

运行 `python3 experiment3/src/replay_trace.py` 即可在本地隔离沙盒里实时重现这一整条修改链，也可直接查看 [第 7 轮完整记录](experiment3/formal/runs/B47/r07.json)、[两道题的左右实转对比图](experiment3/results/B47_replay.jpg) 与 [2×2 撤补丁因子验证](experiment3/results/factorial.csv)（把第 3/7 轮补丁都撤回，隐藏分反而回到 61/120）。

---

## 实验四详解：把经验浓缩成一句“调试口诀”能迁移吗？

为了弥补实验三中“同一对换目标题的两个物体都在同一张老照片里”的局限，实验四设计了三类更严格的反捷径题对：**换目标必须换照片**、**换终点位置翻转转向**、**遮挡其中一张老照片下半部 75%**。8 个先导房间分为学习、校准、适应与留出（留出集含 6 对题，每对必须两题的选图和转向**全部正确**才得 1 分）。

3 个随机种子中，只有 [seed 47 保留的指南](experiment4/runs_v2/47/guide_lock.json)（*“在用物体坐标决定转向之前，先检查点位结果不为空”*）让全新起始程序 `direct` 在留出集上从 **2/6 提升到 3/6 对**；其余 2 个种子保留原指南，未达到预定的 2 种子扩展门槛。

![Guide transfer across four code revisions](experiment4/transfer_curve.png)

---

## 实验五详解：规模相变、协议改进与跨尺度迁移（广度 × 深度大扩展）

为了彻底回答“实验三到底为什么失败——是 4B 太小、是反馈协议太短视，还是从零发现几何太难？”，以及回应 Poster 阶段 TA 提出的“不能只用千问一家，30B 规模应做跨家族横向对比”，我们在双 RTX 5090 上完成了 **190 组密封实验（2,280 次隔离代码生成，含实验三共计 2,460 次）**，覆盖四档 `Qwen3` 尺度（`1.7B / 4B / 14B / 30B-A3B-Instruct-2507-FP8`）、**3 个非 Qwen 同量级 FP8 稠密模型**（`Mistral-Small-24B-Instruct-2501-FP8`、`Gemma-3-27B-IT-FP8`、`GLM-4-32B-0414-FP8`）、五种等预算协议（`A / B / C / C_agg / D`）、两种起始范式（`v0` vs. `floor_geometry`），以及 AI2-THOR 新采 **16 间无捷径房间（`noshortcut_v2`，96 题 / 48 对）** 上的 10-seed 跨尺度导师迁移。全部隐藏集均在原版双层 `chroot + libseccomp + uid 65534` 容器中一次性封存打分（[seal_exp5_container.py](experiment5/src/seal_exp5_container.py)、[sealed_verifier.json](experiment5/sealed_verifier.json)）。

### 1. 感知天花板标尺与 4B 失败归因（Exp 5.0）
- **任务并不是纯噪声无解**：仅在开发集上给针孔几何 `floor_geometry` 拟合一个缩放系数 `1.8×`（修正 `Qwen2.5-VL-7B` 接地点 `point[1]` 系统性偏低导致的距离低估，总调用仍 ≤2 次），开发集从 68 涨至 **80/120**，隐藏集从 63 涨至 **67/120**（换终点全对 **19/30 对**；给定真实证据帧上限为 **69/120**，[exp5_0_ceiling_ruler.csv](experiment5/results/exp5_0_ceiling_ruler.csv)）。
- **4B 到底错在哪**：实验三全部 52 次无效提交中 **47 次（90.4%）死于 `visual budget exceeded`**（重复调工具），且 128 个能跑通的程序里仅 **1 个** 在算式中用到了机器人位移 `right_of_end_m`，**0 个**写出了针孔三角公式（[exp5_0_exp3_failure_audit.csv](experiment5/results/exp5_0_exp3_failure_audit.csv)）。

### 2. 四档模型尺度扩展：30B 迎来显著的迭代相变（Exp 5.1，`v0` 起点）

| 同家族 Qwen3 模型（提示词与预算完全一致） | A 组隐藏 / 120 | B 组隐藏 / 120 | **B − A（95% 区间）** | B 组胜过 `v0` | B 组单次胜出成本 | B 组换终点全对 / 30 | B 组使用位移 `x` / 60 |
| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `Qwen3-1.7B` | 61.4 ± 3.13 | 59.8 ± 0.45 | **-1.33 pp** `[-2.22, -0.61]` | 0 / 5 | ∞ | 0.0 | 24 |
| `Qwen3-4B-Instruct-2507` *(实验三)* | 59.6 ± 0.55 | 59.4 ± 2.07 | **-0.17 pp** `[-2.20, +1.72]` | 1 / 5 | 60 次 / 128.9k tok | 0.0 | 0 |
| `Qwen3-14B` | 59.6 ± 1.67 | 58.8 ± 1.30 | **-0.67 pp** `[-2.59, +1.21]` | 0 / 5 | ∞ | 0.2 | 6 |
| **`Qwen3-30B-A3B-FP8`** | 57.8 ± 1.30 | **61.4 ± 2.61** | **+3.00 pp `[+1.48, +4.46]`** | **4 / 5** | **15 次 / 32.9k tok** | **5.4** | **28** |

- **震撼的同种子对照（Seed 47：`4B B47` vs. `30B B47`）**：在 `4B` 退步到 59/120（换终点 0/30）的同一个 Seed 47 上，`30B B47`（`0bc21e13e727`）自主组合了 `locate()`、`point()` 与 `right_of_end_m`，写出 `lateral = right_offset ± d * (1 - h)`，在隐藏集拿到 **64/120**（开发集 63，**零过拟合**）并一举攻克 **21/30 对换终点题**！同时 `30B C11`（`c8da90c44563`）在隐藏集拿到 **67/120**（追平手动校准的针孔几何标尺）。

### 3. 协议权衡、起始范式与 10-Seed 跨尺度指南迁移（Exp 5.2–5.4）
- **房间分层验证门控（`Arm D`）与聚合诊断（`Arm C_agg`）**（[exp5_main_matrix.csv](experiment5/results/exp5_main_matrix.csv)、[exp5_paired_room_intervals.csv](experiment5/results/exp5_paired_room_intervals.csv)）：
  - 在 `14B` 上，将开发集 12 间房按厨/厅/卧拆为“8 间搜索 + 4 间隐藏门控”的 **Arm D 拿下全场最高隐藏分（`60.6 ± 0.55`）**，显著超越 Arm A（`+0.83 pp [+0.16, +1.72]`），并把过拟合缺口砍半、跨种子方差压到 0.3；
  - 但在 `30B` 上，过于严格的 40 题非退化门控反而拦住了大幅架构跳跃（`D: 59.4` 低于 `B: 61.4`）；而单错例反馈 `C` 虽然刷出最高开发分（62.0），却让隐藏集过拟合缺口飙至 `+7.00 pp`、方差高达 `SD = 4.34`。
- **范式内精修（`floor_geometry` 起点）**：从 `floor_geometry`（开发 68 / 隐藏 63）出发，`14B` 在 A/B 两组拿下 **5/10 次隐藏胜出**（A 组均值 `63.8 ± 0.84`，最高 `A101` 达 **65/120**、换终点 11/30，过拟合缺口 **-0.17 pp**），与从 `v0` 出发 0/25 胜形成鲜明反差。
- **10-Seed 跨尺度「30B 导师 → 4B 学生」迁移**（[exp5_mentor_transfer.csv](experiment5/results/exp5_mentor_transfer.csv)）：在 8 房间 `pilot` 与新采 16 房间 `noshortcut_v2` 合计 80 组配对实验中，`30B` 导师写出了 **19/20 条高质量物理规则**（如检查横向位移符号与朝向一致），但冻结的 `4B` 学生在单步校准中 **0/20** 能将其成功落地为净胜代码，4 组 10-seed 实验在留出集均为 0/10 净胜，清晰揭示了**“强导师理解 → 弱学生执行”的断层**。

### 4. ~30B 级跨家族横向对照（Exp 5.5：Qwen3 vs. GLM-4 vs. Mistral vs. Gemma-3，同 FP8、`v0` 起点）

回应 Poster 评审建议，我们在完全相同的协议（`v0` 起点、`A / B / D` 三组、5 匹配种子 × 12 轮、同一双层密封容器打分）下补跑了 **3 个非 Qwen 家族的 24B–32B FP8 稠密模型**（新增 540 次隔离提案）：

| 跨家族 FP8 模型（`v0` 隐藏 = 61） | 家族 / 架构 | A（重写） | B（纯迭代） | D（房间门控） | 最优组 vs. A（95% 区间） | 胜过 `v0` / 单次胜出成本 | 最优组换终点全对 / 30 | 使用位移 `x` (A/B/D) |
| --- | --- | ---: | ---: | ---: | :---: | :---: | ---: | :---: |
| **`Qwen3-30B-A3B-FP8`** | Aliyun / 30B MoE | 57.8 ± 1.30 | **61.4 ± 2.61** | 59.4 ± 0.89 | **B−A: +3.00 pp `[+1.50, +4.44]`** | **4/5**（15 次 / 32.9k tok） | **5.4** *(最高 21)* | 34 / 28 / 36 |
| **`GLM-4-32B-0414-FP8`** | 智谱 / 32B Dense | 58.4 ± 1.82 | 59.0 ± 0.71 | **61.4 ± 3.85** | **D−A: +2.50 pp `[+1.43, +3.55]`** | 1/5（60 次 / 133.2k tok） | 0.2 *(D101 达 68/120)* | 9 / 21 / 29 |
| **`Mistral-Small-24B-FP8`** | Mistral / 24B Dense | 59.6 ± 1.82 | 60.6 ± 1.14 | **61.0 ± 3.00** | D−A: +1.17 pp `[-0.77, +3.09]` | 1/5（60 次 / 162.7k tok） | 0.0 *(D101 达 66/120)* | 5 / 8 / 26 |
| **`Gemma-3-27B-IT-FP8`** | Google / 27B Dense | 60.0 ± 1.00 | **60.2 ± 0.45** | 59.8 ± 0.84 | B−A: +0.17 pp `[-0.60, +0.86]` | 0/15（∞） | 0.0 | 1 / 4 / 4 |

- **四个核心发现**：
  1. **迭代收益不局限于 Qwen 一家，但最优协议因家族而异**：`Qwen3-30B-A3B` 在无门控 **Arm B** 最强（`+3.00 pp`，Arm D 反而掉到 59.4）；而 **GLM-4-32B** 与 **Mistral-Small-24B** 在 **Arm D（房间门控）** 下才显著拉升（`GLM-4` 的 **D−A = +2.50 pp `[+1.43, +3.55]`**、**D−B = +2.00 pp `[+0.74, +3.44]`**，`Mistral` 将过拟合缺口从 `+6.17 pp` 压到 `+4.00 pp`）；`Gemma-3-27B` 虽然代码合法率最高（78–83%），但几乎从不调用位移 `right_of_end_m`（仅 1–4/60 次），三组均停在 ~60/120、0/15 胜过 `v0`。
  2. **“基线至关重要”跨四个家族普遍成立**：四个家族在 24B–32B FP8 上的最高均值全部封顶在 **61.4/120**（仅比原始 5 行 `v0` 高 **+0.33 pp**）。
  3. **稳定性与单次胜出成本差异悬殊**：只有 `Qwen3-30B-A3B` B 组稳定过线（**4/5** 次胜过 `v0`，单次胜出成本仅 15 次调用 / 32.9k tok），而 `GLM-4-32B` D 组与 `Mistral-24B` D 组均由单一种子拉高均值（`1/5` 胜，单次成本高出 4 倍）。
  4. **单一种子高分的代码拆解再次证明「成对换终点」指标不可替代**：`GLM-4-32B D101`（`68/120`）与 `Mistral-24B D101`（`66/120`）源码审查显示，二者均靠画面左右启发式（`point[0] < 0.5` / `horizontal_fraction > other_horizontal_fraction`）刷出高总分，**换终点全对均为 `0/30`**；跨四大家族，仍只有 `Qwen3-30B-A3B` B 组（`5.4/30`，最高 `21/30`）自发写出了真正融合机器人位移的跨停靠点几何规则。

---

## 仓库目录与 Track A5 复现索引

- **实验一档案**：[封存协议](experiment1/protocol.md) · [24 组选图配方](experiment1/src/reacquisition_methods.py) · [36 轮搜索记录](experiment1/search) · [冻结版本哈希](experiment1/search/frozen_versions.json) · [隐藏集打分](experiment1/evaluation/hidden) · [换图因果诊断](experiment1/swaps/pairs.csv) · [离线校验脚本](experiment1/audit.py)
- **实验二档案**：[扩容协议](experiment2/protocol.md) · [25 种决策规则](experiment2/src/route_rsi_methods.py) · [房间划分](experiment2/rooms.json) · [检查点哈希锁](experiment2/checkpoint_lock.json) · [120 轮搜索记录](experiment2/search) · [隐藏集密封结果](experiment2/test) · [离线校验脚本](experiment2/audit.py)
- **实验三档案**：[全部 180 次尝试](experiment3/formal/runs) · [锁定检查点](experiment3/formal/candidate_lock.json) · [逐程序隐藏集结果](experiment3/formal/hidden_results) · [冻结输入与拆分](experiment3/dataset)
- **实验四档案**：[先导房间划分](experiment4/dataset/pilot/split.json) · [v2 运行记录](experiment4/runs_v2) · [密封先导成绩](experiment4/pilot_results_v2) · [算力开销](experiment4/budget.csv)
- **实验五档案**：[预注册哈希](experiment5/prerun_lock.json) · [全部 2,280 次尝试](experiment5/runs) · [锁定检查点](experiment5/candidate_lock.json) · [双层密封容器凭据](experiment5/sealed_verifier.json) · [隐藏集打分](experiment5/hidden_results) · [AI2-THOR 16 新房数据集](experiment5/dataset/noshortcut_v2) · [10-seed 导师迁移记录](experiment5/mentor_runs) · [双 RTX 5090 复跑手册](experiment5/RUNBOOK_2x5090.md)
- **环境与权重哈希**：[推理环境](pilot/policyenv.freeze) · [仿真环境](pilot/simenv.freeze) · [数据集哈希](experiment3/formal/dataset_lock.json) · [视觉权重哈希](protocol/model.sha256) · [完整预运行清单](experiment3/formal/prerun_lock.json)（发布版已将机器本地权重路径统一替换为可移植模型名称）。
- **Track A5 核查清单对应入口**：单次密封隔离评测（[isolated_reacquisition.sh](experiment1/src/isolated_reacquisition.sh)、[expanded_isolate.sh](experiment2/src/expanded_isolate.sh)、[score_sealed.py](experiment3/src/score_sealed.py)、[isolation.py](experiment3/src/isolation.py)、[execute.py](experiment3/src/execute.py)、[seal_exp5_container.py](experiment5/src/seal_exp5_container.py)）；同预算对照与耗时单列（[experiment1/results/budget.csv](experiment1/results/budget.csv)、[experiment2/results/proposal_budget.csv](experiment2/results/proposal_budget.csv)、[experiment3/results/cost.csv](experiment3/results/cost.csv)、[exp5_cost_and_compliance.csv](experiment5/results/exp5_cost_and_compliance.csv)）；过拟合缺口与跨种子方差（[main.csv](experiment3/results/main.csv)、[exp5_main_matrix.csv](experiment5/results/exp5_main_matrix.csv)）；一键离线复现与实时轨迹回放（[experiment1/audit.py](experiment1/audit.py)、[experiment2/audit.py](experiment2/audit.py)、[analyze_results.py](experiment3/src/analyze_results.py)、[replay_trace.py](experiment3/src/replay_trace.py)、[experiment4/audit.py](experiment4/audit.py)、[analyze_exp5.py](experiment5/src/analyze_exp5.py)）。
