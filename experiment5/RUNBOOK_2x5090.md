# Experiment 5 — 双 RTX 5090 (64GB) 远程执行手册

本目录包含在 `experiment3` / `experiment4` 基础上扩展的全套 **广度 × 深度新实验 (`experiment5`)** 代码，严格遵守 Track A5 预注册与密封单次评测协议（[prerun_lock.json](prerun_lock.json)）。

---

## 0. 已在本地跑完的基线诊断（Exp 5.0，无需 GPU）

运行 `python3 experiment5/src/ceiling_audit.py` 已生成：
- [results/exp5_0_ceiling_ruler.csv](results/exp5_0_ceiling_ruler.csv)：证明在 `dev` 上仅校准桌面高度缩放因子（`scale=1.8x`，总调用仍 ≤ 2 次），`dev` 可达 **80/120**、密封 `hidden` 可达 **67/120**（Oracle 选帧为 **69/120**），显著超越 `v0`（61/120），将**视觉感知噪声天花板**与**代码搜索损失**定量分离。
- [results/exp5_0_exp3_failure_audit.csv](results/exp5_0_exp3_failure_audit.csv)：证明 `experiment3` 全部 52 次无效生成中有 **47 次（90.4%）死于 `visual budget exceeded`**，且 128 个有效程序中仅 **1 个（`A71/r04`）** 在计算中实际读取了 `right_of_end_m`、**0 个**使用了针孔几何三角函数。

---

## 1. 同步代码到远程双 5090 服务器

在本地 Mac 终端执行（替换 `<USER>@<SERVER_IP>:/path/to/a5-navigation-memory`）：

```bash
rsync -avz --exclude '__pycache__' \
  /Users/cyan/Documents/Gemini/final/a5-navigation-memory/experiment5/ \
  <USER>@<SERVER_IP>:/path/to/a5-navigation-memory/experiment5/
```

如果本地 `experiment3` 更新过分析脚本，也可以直接同步整个仓库目录。

---

## 2. 配置远程服务器的模型路径

在远程服务器仓库根目录下激活原推理环境（对应 `pilot/policyenv.freeze`）。默认模型环境变量如下（若服务器上权重放在本地目录如 `models/coder`、`models/qwen-vl`，直接 `export` 覆盖即可；若服务器断网，加 `export EXTRA_FLAGS="--local-only"`）：

```bash
export MODEL_4B="Qwen/Qwen3-4B-Instruct-2507"          # 或本地路径如 models/coder
export MODEL_14B="Qwen/Qwen2.5-Coder-14B-Instruct"     # 单卡 32GB BF16 可装下，双卡并行跑不同 seeds
export MODEL_30B="Qwen/Qwen3-30B-A3B-Instruct-2507"    # 或 Qwen/Qwen2.5-Coder-32B-Instruct，双卡 64GB auto 切分
export VLM_MODEL="Qwen/Qwen2.5-VL-7B-Instruct"         # 或 models/qwen-vl
export CLIP_MODEL="openai/clip-vit-base-patch32"       # 或 models/clip
```

---

## 3. 分阶段一键开跑（均支持断点续跑）

### 阶段 A：主矩阵搜索（Exp 5.1 规模扩展 + Exp 5.2 聚合诊断/房间验证门控 + Exp 5.3 几何起点对照）
全程**只读 `dataset/dev`**，4B / 14B 自动双卡并行（GPU 0 跑 seeds `11,29,47`，GPU 1 跑 `71,101`），30B 自动横跨双卡运行，完成后自动生成 `experiment5/candidate_lock.json`：

```bash
bash experiment5/launch_2x5090.sh search
```
> 预计耗时：双 5090 约 **1.5–2.5 小时**。

### 阶段 B：跨尺度「30B 导师 → 4B 学生」10-Seed 指南迁移（Exp 5.4，基于现有 pilot 8 房间）
自动分阶段加载模型（先用 30B 生成并校准 10 个随机种子的 ≤35 词指南，释放显存后再加载 4B 学生在全新起点 `direct`/`identify` 上做适应，不会爆显存）：

```bash
bash experiment5/launch_2x5090.sh mentor
```
> 预计耗时：双 5090 约 **20–30 分钟**。

### 阶段 C（可选扩展）：AI2-THOR 新采 16 个无捷径房间（96 题 / 48 对）+ 双卡 VLM 特征提取 + 10-Seed 迁移
如果服务器上保留了 `simenv`（`ai2thor==5.0.0`）：

```bash
# 1) 在 simenv 环境下采样 16 个与 experiment4 完全不重叠的新房间（每房含 target / endpoint / reliability 三组配对）
conda activate simenv   # 替换为你的仿真环境名
python3 experiment5/src/collect_noshortcut.py collect

# 2) 切回 policyenv，双 5090 并行提取 Qwen2.5-VL-7B + CLIP 冻结视觉特征（~3 分钟跑完 96 题）
conda activate policyenv
CUDA_VISIBLE_DEVICES=0 python3 experiment5/src/collect_noshortcut.py features --vlm-model "$VLM_MODEL" --clip-model "$CLIP_MODEL" --shard 0 --shards 2 $EXTRA_FLAGS &
CUDA_VISIBLE_DEVICES=1 python3 experiment5/src/collect_noshortcut.py features --vlm-model "$VLM_MODEL" --clip-model "$CLIP_MODEL" --shard 1 --shards 2 $EXTRA_FLAGS &
wait

# 3) 在新采的 16 房间数据集上跑 10-seed 4B 自导 vs 30B->4B 跨尺度指南迁移
bash experiment5/launch_2x5090.sh mentor_v2
```

### 阶段 D：密封单次 Hidden 评测（最后只执行一次！）
在原项目的密封隔离容器（root / `libseccomp` + `chroot` 可用环境）中运行：

```bash
A5_SEALED_WORKER=1 bash experiment5/launch_2x5090.sh seal_score
```
*(注：若在非 root 普通用户环境仅需 Python `-I -S` 子进程隔离评测，可执行 `python3 experiment5/src/lock_and_score_sealed.py score-hidden --allow-unsealed-local-test && python3 experiment5/src/analyze_exp5.py`，但正式提交建议用容器内的 `A5_SEALED_WORKER=1`。)*

---

## 4. 把结果拉回本地 Mac 分析与写论文

跑完后只需拉回轻量 JSON 与 CSV（无需拉回几 GB 的模型或仿真缓存）：

```bash
rsync -avz \
  <USER>@<SERVER_IP>:/path/to/a5-navigation-memory/experiment5/ \
  /Users/cyan/Documents/Gemini/final/a5-navigation-memory/experiment5/
```

拉回后在本地直接运行纯标准库离线汇总脚本即可校验全部哈希并生成最终论文三线表数据：

```bash
python3 experiment5/src/ceiling_audit.py
python3 experiment5/src/analyze_exp5.py
```
