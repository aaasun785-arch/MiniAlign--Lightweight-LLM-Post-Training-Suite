# CS336 Spring 2026 Assignment 5: Alignment (Reasoning RL & RLHF)

本仓库为 Stanford **CS336 Spring 2026 Assignment 5 (Alignment)** 的完整实现与实验代码，包含：
- **核心部分（Reasoning RL）**：基于 `OLMo-2-0425-1B` 与 `GSM8K` 的 Prompting Baselines、标准 On-policy **GRPO**、算法变体（**GRPO-constant**、**Dr. GRPO**、**RFT**、**MaxRL**）以及 Off-policy 重要性重加权与裁剪（**noclip**、**GRPO**、**GSPO**）。
- **选做部分（Safety & RLHF Supplement）**：指令微调（**SFT**）、直接偏好优化（**DPO**）及在 MMLU / GSM8K / AlpacaEval / SimpleSafetyTests 上的评测脚本。
- **理论与思考题解答**：见 [grpo_writeup_answers.md](./grpo_writeup_answers.md)。

---

## 目录结构

```text
.
├── cs336_alignment/
│   ├── grpo.py                 # GRPO 全套核心组件与 train_step（含 zero-advantage 剪枝）
│   ├── SFT.py                  # Packed SFT 数据集与训练组件
│   ├── dpo.py                  # DPO 损失函数实现
│   ├── look_at_hh.py           # Anthropic HH 偏好数据加载与预处理
│   ├── MMLU.py / GSM8K.py      # MMLU 与 GSM8K 解析与评测工具
│   ├── checkpoint.py           # HuggingFace 模型与分词器加载
│   ├── drgrpo_grader.py        # 数学答案解析与打分器（r1_zero / question_only）
│   ├── vllm_utils.py           # vLLM 服务生命周期与 NCCL 跨卡权重同步
│   ├── modal_utils.py          # Modal 双卡 B200 作业提交工具
│   └── prompts/                # r1_zero / r1_zero_three_shot_gsm8k / question_only 模板
├── scripts/
│   ├── grpo_experiment_standard.py       # GRPO 主训练脚本（支持双卡 vLLM 与单卡 Colab L4）
│   ├── eval_grpo_prompting_baselines.py  # OLMo-2-0425-1B Prompting Baselines 评测
│   ├── sft.py                            # SFT 训练脚本
│   ├── dpo_training.py                   # DPO 训练脚本（含断点续训）
│   └── eval_*.py                         # MMLU / GSM8K / AlpacaEval / SimpleSafetyTests 评测脚本
├── tests/
│   ├── adapters.py             # 测试适配器接口
│   └── test_grpo.py            # GRPO 单元测试套件（19/19 通过）
├── grpo_writeup_answers.md     # 讲义全部理论推导与思考题解答
└── pyproject.toml              # uv 依赖配置
```

---

## 环境配置与测试

本项目使用 `uv` 管理 Python 3.12 环境：

```bash
# 安装依赖（flash-attn 需分两步同步）
uv sync --no-install-package flash-attn
uv sync
```

运行 GRPO 核心单元测试：

```bash
uv run pytest tests/test_grpo.py
```

---

## 核心实现概览（`cs336_alignment/grpo.py`）

- `tokenize_prompt_and_output`：无特殊 token 拼接 prompt 与 response，生成右移对齐的 `input_ids`、`labels` 与 `response_mask`。
- `get_response_log_probs`：计算逐 token 条件对数概率 $\log \pi_\theta(y_t \mid x, y_{<t})$ 及可选的 next-token 信息熵。
- `compute_rollout_rewards`：调用 `reward_fn` 批量打分，返回 `raw_rewards` 及总分/格式分/答案分统计。
- `compute_group_normalized_rewards`：支持 `baseline`（`mean` / `none`）与 `advantage_normalizer`（`std` / `none` / `mean`），覆盖 GRPO、Dr. GRPO、RFT、MaxRL。
- `compute_policy_gradient_loss`：支持 `importance_reweighting_method`（`none` / `noclip` / `grpo` / `gspo`）及 clip 比例统计。
- `aggregate_loss_across_microbatch`：支持按序列长度平均（`sequence`）和固定常数归一化（`constant`）。
- `grpo_train_step`：整合打分、分组归一化、zero-advantage 样本剪枝、梯度累积、梯度裁剪与优化器更新。

---

## 实验运行指南

### 1. Prompting Baselines 评测

```bash
uv run python scripts/eval_grpo_prompting_baselines.py \
    --model-path allenai/OLMo-2-0425-1B \
    --backend vllm
```

### 2. 标准 On-policy GRPO（双卡 GPU + vLLM Server）

默认超参对齐讲义要求（`lr=1e-5`, `rollout_batch_size=train_batch_size=256`, `group_size=8`, `gradient_accumulation_steps=32`, `max_tokens=512`, `r1_zero` prompt）：

```bash
# 50 步冒烟验证
uv run python -u scripts/grpo_experiment_standard.py \
    --num-rollout-steps 50 \
    --seed 0

# 200 步正式实验（4 个随机种子）
for seed in 0 1 2 3; do
  uv run python -u scripts/grpo_experiment_standard.py \
      --num-rollout-steps 200 \
      --seed $seed \
      --wandb-group grpo_standard
done
```

### 3. 单卡 Colab L4 运行模式（免 vLLM + SDPA + 8-bit AdamW + 断点续训）

```bash
python -u scripts/grpo_experiment_standard.py \
    --backend hf \
    --model-id allenai/OLMo-2-0425-1B \
    --policy-device cuda:0 \
    --attn-implementation sdpa \
    --gradient-checkpointing \
    --use-8bit-adam \
    --num-rollout-steps 50 \
    --rollout-batch-size 256 \
    --train-batch-size 256 \
    --group-size 8 \
    --gradient-accumulation-steps 64 \
    --hf-gen-batch-size 32 \
    --n-val-examples 256 \
    --eval-every 10 \
    --save-every 10 \
    --resume \
    --seed 0
```

### 4. 算法变体与 Off-policy 实验复用

`scripts/grpo_experiment_standard.py` 通过命令行参数直接切换所有实验变体：

- **Dr. GRPO**：`--baseline mean --advantage-normalizer none --loss-normalization constant`
- **RFT**：`--baseline none --advantage-normalizer none --loss-normalization constant`
- **MaxRL**：`--baseline mean --advantage-normalizer mean --loss-normalization constant`
- **Off-policy GRPO (32×)**：`--train-batch-size 8 --gradient-accumulation-steps 1 --importance-reweighting-method grpo --cliprange 0.2`
- **Off-policy GSPO (32×)**：`--train-batch-size 8 --gradient-accumulation-steps 1 --importance-reweighting-method gspo --cliprange 3e-4`
- **Prompt 消融**：`--prompt-name question_only` 或 `--prompt-name r1_zero_three_shot`

---

## 讲义理论题与思考题

所有数学推导与概念对比题（`baseline_calcs`、`think_about_length_normalization`、`think_about_rft`、`derive_difficulty_reweightings`、`think_about_advantage_normalization`、`derive_surrogate_objectives`、`think_about_importance_reweighting`）的完整解答见 [grpo_writeup_answers.md](./grpo_writeup_answers.md)。
