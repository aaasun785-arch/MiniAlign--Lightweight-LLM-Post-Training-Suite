# CS336 Assignment 5 (Alignment: Reasoning RL) 讲义理论与思考题解答

本文档整理并解答 `cs336_spring2026_assignment5_alignment.pdf` 中的全部理论推导题与思考题（涵盖 Section 4、Section 5、Section 6）。

---

## 1. Problem (`baseline_calcs`): 策略梯度估计器的方差计算

**设定**：二元动作空间 $\mathcal{A} = \{0, 1\}$，策略 $\pi_\theta(A=1) = p = \sigma(\theta)$，$\pi_\theta(A=0) = 1 - p$，二值奖励 $r(A) = \mathbb{1}\{A = 1\}$。样本 $A_1, \dots, A_n \stackrel{\text{iid}}{\sim} \pi_\theta$。

首先计算对数概率的导数（利用 $\sigma'(\theta) = p(1-p)$）：
- 当 $A = 1$：$\nabla_\theta \log \pi_\theta(1) = \frac{\sigma'(\theta)}{\sigma(\theta)} = 1 - p$
- 当 $A = 0$：$\nabla_\theta \log \pi_\theta(0) = \frac{-\sigma'(\theta)}{1 - \sigma(\theta)} = -p$

---

### (a) 无 baseline 策略梯度估计器的方差

估计器为 $\hat{g} = \frac{1}{n}\sum_{i=1}^n Z_i$，其中 $Z_i = r(A_i)\nabla_\theta \log \pi_\theta(A_i)$：
- 以概率 $p$（$A_i = 1$）：$Z_i = 1 \cdot (1 - p) = 1 - p$
- 以概率 $1 - p$（$A_i = 0$）：$Z_i = 0 \cdot (-p) = 0$

计算一阶矩和二阶矩：
$$\mathbb{E}[Z_i] = p(1 - p)$$
$$\mathbb{E}[Z_i^2] = p(1 - p)^2$$
$$\text{Var}(Z_i) = \mathbb{E}[Z_i^2] - \big(\mathbb{E}[Z_i]\big)^2 = p(1 - p)^2 - p^2(1 - p)^2 = p(1 - p)^3$$

因为 $Z_1, \dots, Z_n$ 独立同分布，估计器的方差为：
$$\text{Var}(\hat{g}) = \frac{p(1 - p)^3}{n}$$

---

### (b) 带常数 baseline $b$ 的策略梯度估计器的方差

令 $Z_i(b) = (r(A_i) - b)\nabla_\theta \log \pi_\theta(A_i)$：
- 以概率 $p$（$A_i = 1$）：$Z_i(b) = (1 - b)(1 - p)$
- 以概率 $1 - p$（$A_i = 0$）：$Z_i(b) = (-b)(-p) = bp$

计算期望（验证 baseline 不改变期望）：
$$\mathbb{E}[Z_i(b)] = p(1 - b)(1 - p) + (1 - p)bp = p(1 - p)$$

计算二阶矩与方差：
$$\mathbb{E}\big[Z_i(b)^2\big] = p(1 - b)^2(1 - p)^2 + (1 - p)b^2 p^2 = p(1 - p)\Big[(1 - b)^2(1 - p) + b^2 p\Big]$$
$$\begin{aligned}
\text{Var}\big(Z_i(b)\big) &= p(1 - p)\Big[(1 - 2b + b^2)(1 - p) + b^2 p - p(1 - p)\Big] \\
&= p(1 - p)\Big[(1 - p)^2 - 2b(1 - p) + b^2\Big] \\
&= p(1 - p)\big(b - (1 - p)\big)^2
\end{aligned}$$

因此估计器的方差为：
$$\text{Var}\big(\hat{g}(b)\big) = \frac{p(1 - p)(b - 1 + p)^2}{n}$$

**讨论**：
- 方差关于 $b$ 是二次函数，在 $b^* = 1 - p$ 时取得最小值 $0$（此时 $A=1$ 和 $A=0$ 对应的 $Z_i(b^*)$ 均为常数 $p(1-p)$）。
- 注意最优方差最小化 baseline 是 $b^* = 1 - p$，而不是奖励期望 $p$，这是因为两个动作的梯度大小 $|1-p|$ 与 $|-p|$ 不同，最优 baseline 是按 $\|\nabla_\theta \log \pi_\theta(A)\|^2$ 加权的期望奖励。

---

### (c) 代入 $b = p$ 时的方差及其与无 baseline 的比较

将 $b = p$ 代入 (b) 的结果：
$$\text{Var}\big(\hat{g}(p)\big) = \frac{p(1 - p)(2p - 1)^2}{n}$$

与无 baseline 的方差 $\text{Var}(\hat{g}) = \frac{p(1 - p)(1 - p)^2}{n}$ 比较，只需比较 $(2p - 1)^2$ 与 $(1 - p)^2$：
$$(2p - 1)^2 - (1 - p)^2 = p(3p - 2)$$

因此结果**取决于 $p$（有时更低，有时更高）**：
- 当 $0 < p < \frac{2}{3}$ 时：$(2p - 1)^2 < (1 - p)^2$，带 $b = p$ 的方差**更低**（尤其在 $p = 0.5$ 时方差为 $0$）；
- 当 $p = \frac{2}{3}$ 时：两者方差**相等**；
- 当 $\frac{2}{3} < p < 1$ 时：$(2p - 1)^2 > (1 - p)^2$，带 $b = p$ 的方差反而**更高**（因为此时 $b=p$ 离最优 $b^*=1-p$ 反而比 $b=0$ 更远）。

---

## 2. Problem (`think_about_length_normalization`): 序列归一化 vs 常数归一化

- **Sequence normalization（标准 GRPO）**：每条回答先除以自身长度 $\text{len}(y)$，再对序列求平均；每条序列总权重相同，但长序列里每个 token 权重为 $1/\text{len}(y)$。
- **Constant normalization（Dr. GRPO）**：对所有有效 token 的 loss 求和后除以固定常数 $Z$（如 $B \cdot G \cdot L_{\max}$）；每个 token 权重完全相同，长序列对梯度的总贡献更大。

### 优缺点对比

| 维度 | Sequence Normalization（标准 GRPO） | Constant Normalization（Dr. GRPO） |
| :--- | :--- | :--- |
| **理论无偏性** | **有偏**：改变了原始策略梯度的期望，引入长度偏差（Length Bias） | **无偏**：忠实于 $\nabla_\theta \log \pi_\theta(y\mid x) = \sum_t \nabla_\theta \log \pi_\theta(y_t\mid x, y_{<t})$ |
| **对回答长度的激励** | $A>0$ 时偏好更短的正确回答；$A<0$ 时对长错题的惩罚被 $1/\text{len}(y)$ 稀释，容易诱导**答错时越写越长** | 对长正确回答给予充分正向梯度，对长错误回答给予完整惩罚，消除长度偏差 |
| **梯度方差与稳定性** | **方差更低、更稳定**：不会因少数超长 rollout 主导整个 batch 的梯度 | **方差更高**：长回答梯度模长更大，对学习率和梯度裁剪更敏感；且早期回答很短时除以固定大常数 $Z$ 会导致有效步长偏小 |
| **梯度累积** | 需要按每个 microbatch 的序列数占比重新加权 | 各 microbatch 直接求和除以同一个 $Z$，与拆分方式无关 |

### 适用场景
- **更适合 Constant normalization**：数学、代码等需要**长思维链（CoT）推理**的任务，或观察到模型在标准 GRPO 下出现“答不对就啰嗦拉长”的退化现象。
- **更适合 Sequence normalization**：回答长度差异极大导致梯度方差过高、训练不稳，或任务本身明确希望鼓励更简洁的回复。

---

## 3. Problem (`think_about_rft`): 对比 RFT 与 Dr. GRPO

在二值奖励 $r(y \mid x) \in \{0, 1\}$ 下，$\mathbb{1}\{r(y^{(j)}\mid x) = 1\} = r(y^{(j)}\mid x)$。

### 1. 异同对比
- **RFT**：等价于**不带 baseline 的 REINFORCE（$b=0$）**。只对正确样本赋予 $+1$ 权重（做最大似然 SFT），对错误样本权重为 $0$（完全忽略）；即使一组 $G$ 个 rollout 全对（$\mu=1$），RFT 仍会全部做正向更新。
- **Dr. GRPO**：带**组内均值 baseline（$b=\mu$）的 REINFORCE**。正确样本权重为 $1-\mu$（正向拉升），错误样本权重为 $-\mu$（负向压低）；当组内全对或全错时梯度为 $0$。

### 2. 期望是否相同？
**方向完全一致，仅相差一个常数因子 $\frac{G-1}{G}$**：
- RFT 的期望为 $\frac{G}{Z}\nabla_\theta \mathbb{E}_{y\sim\pi_\theta}[r(y\mid x)]$；
- Dr. GRPO 的期望为 $\frac{G-1}{Z}\nabla_\theta \mathbb{E}_{y\sim\pi_\theta}[r(y\mid x)] = \frac{G-1}{G}\mathbb{E}[\text{RFT}]$（因为 $\mu$ 中包含当前样本自身权重 $\frac{1}{G}$）。

因此，**on-policy RFT 本质上就是优化期望奖励 $J_\theta$ 的合法策略梯度估计器**（$\frac{G-1}{G}$ 可被学习率吸收）。

### 3. 哪一个方差更低？
在 LLM 场景下，不同轨迹的 $\|\nabla_\theta \log \pi_\theta(y\mid x)\|$ 量级相近，令方差最小的常数 baseline 近似等于期望奖励 $p = \mathbb{E}[r(y\mid x)]$。因此 **Dr. GRPO 通常方差更低**——尤其当正确率 $p$ 较高时，RFT 仍会在全对样本上产生大幅噪声梯度，而 Dr. GRPO 通过减去 $\mu$ 将其中心化甚至归零。当 $p$ 极低时，两者权重接近，方差差距缩小。

### 4. 适用场景
- **更偏好 RFT**：训练初期正确率很低、算力受限时（可完全跳过 $r=0$ 的样本不做反向传播，大幅加速）；追求极高训练稳定性、避免负梯度导致熵塌缩或乱码崩溃时；或希望混入离线/外部正确轨迹时。
- **更偏好 Dr. GRPO**：模型中后期已有一定正确率（跳过全对组，把更新集中在边界难题上，样本效率更高）；以及需要通过负梯度主动抑制固定错误模式（如格式错误、复读、幻觉推理）时。

---

## 4. Problem (`derive_difficulty_reweightings`): 推导不同 Advantage 归一化的难度重加权

令 $\eta(x) = \mathbb{E}_{y\sim\pi_\theta}[r(y\mid x)]$ 表示当前策略在题目 $x$ 上的期望奖励（二值奖励下 $r(y\mid x) \sim \text{Bernoulli}(\eta(x))$）。

当 $Z = G$ 且 $G \to \infty$ 时，由大数定律：
$$\mu = \frac{1}{G}\sum_{j=1}^G r(y^{(j)}\mid x) \to \eta(x), \qquad \text{std} = \sqrt{\frac{1}{G}\sum_{j=1}^G (r(y^{(j)}\mid x)-\mu)^2} \to \sqrt{\eta(x)(1-\eta(x))}$$
且由于常数 baseline $\eta(x)$ 不改变期望：
$$\mathbb{E}_{y\sim\pi_\theta}\big[(r(y\mid x)-\eta(x))\nabla_\theta \log \pi_\theta(y\mid x)\big] = \nabla_\theta \mathbb{E}_{y\sim\pi_\theta}[r(y\mid x)]$$

对比替代目标 $\nabla_\theta J_{\theta, w} = \mathbb{E}_{x\sim\rho}\big[w(x, \text{stopgrad}(\pi_\theta))\nabla_\theta \mathbb{E}_{y\sim\pi_\theta}[r(y\mid x)]\big]$：

### (a) Dr. GRPO
$$w(x, \text{stopgrad}(\pi_\theta)) = 1$$
**推导**：当 $Z=G$ 时有限样本期望为 $\frac{G-1}{G}\nabla_\theta \mathbb{E}_{y\sim\pi_\theta}[r(y\mid x)]$，$G\to\infty$ 时 $\frac{G-1}{G}\to 1$，故 $w = 1$（无重加权）。

### (b) GRPO（除以组内标准差）
$$w(x, \text{stopgrad}(\pi_\theta)) = \frac{1}{\sqrt{\eta(x)\big(1 - \eta(x)\big)}}$$
（对 $0 < \eta(x) < 1$；$\eta(x) \in \{0, 1\}$ 时分子为 $0$。）

**推导**：$G\to\infty$ 时 $\text{std} \to \sqrt{\eta(x)(1-\eta(x))}$，它只依赖 $x$ 和 $\text{stopgrad}(\pi_\theta)$、与单个 $y^{(j)}$ 无关，提到期望外即得 $w = \frac{1}{\sqrt{\eta(x)(1-\eta(x))}}$。

### (c) MaxRL（除以组内均值）
$$w(x, \text{stopgrad}(\pi_\theta)) = \frac{1}{\eta(x)}$$
（对 $\eta(x) > 0$。）

**推导**：$G\to\infty$ 时分母 $\mu \to \eta(x)$，提到期望外即得 $w = \frac{1}{\eta(x)}$。注意 $\frac{1}{\eta(x)}\nabla_\theta \eta(x) = \nabla_\theta \log \eta(x)$，即 MaxRL 等价于最大化答对概率的对数似然 $\mathbb{E}_{x\sim\rho}[\log \eta(x)]$。

---

## 5. Problem (`think_about_advantage_normalization`): 三种 Advantage 归一化的对比

| 归一化方式 | 等价难度权重 $w(\eta)$ | 优点 | 缺点 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **无归一化（Dr. GRPO）** | $1$（均匀） | 无偏优化真实平均准确率 $J_\theta$；在极难/极易题上不会放大噪声 | 难题梯度信号弱（$\eta$ 小时很少答对），可能过度集中在中等难度题上 | 追求严格优化平均准确率、题目难度分布较均匀、或数据存在标注噪声时 |
| **除以标准差（GRPO）** | $\frac{1}{\sqrt{\eta(1-\eta)}}$（U 型对称） | 让每道题的梯度范数大致归一，训练数值较稳定；相比无归一化能提升难题权重 | **同时放大极简单题（$\eta\to 1$）和极难题（$\eta\to 0$）的权重**；当 $\eta$ 接近 0 或 1 时，单条异常样本（或错误标注）会被 $\frac{1}{\text{std}}$ 剧烈放大 | 题目梯度尺度差异大、需要快速稳定收敛的通用 RL 基线 |
| **除以均值（MaxRL）** | $\frac{1}{\eta}$（单调递减） | **只放大难题、不放大简单题**，符合直觉且对应最大化 $\log \eta(x)$；随着简单题被掌握，自动把算力聚焦在未攻克的难题上 | 当 $\eta(x)$ 极小时（如 8 条里仅 1 条靠蒙对），$1/\mu$ 会极大放大偶然正确或误判样本的方差，需要足够的 $G$ 或合适的 `advantage_eps` | 题目难度跨度大、希望持续攻克长尾难题、且验证器（reward function）高度可靠时 |

---

## 6. Problem (`derive_surrogate_objectives`): Pairwise 重要性重加权的替代目标

给定 pairwise 策略梯度估计器（式 55）：
$$\mathbb{E}_{x\sim\rho}\mathbb{E}_{y\sim\pi_0(\cdot\mid x)}\left[\sum_{t=1}^{L/2} \frac{\pi_\theta(y_{2t-1}\mid x, y_{<2t-1})\pi_\theta(y_{2t}\mid x, y_{<2t})}{\pi_0(y_{2t-1}\mid x, y_{<2t-1})\pi_0(y_{2t}\mid x, y_{<2t})}\,r(y\mid x)\,\nabla_\theta \log\!\Big(\pi_\theta(y_{2t-1}\mid x, y_{<2t-1})\pi_\theta(y_{2t}\mid x, y_{<2t})\Big)\right]$$

### 结论（替代目标）
定义第 $t$ 个成对替代策略 $\tilde{\pi}_t^{\text{pair}}(y\mid x)$：在生成整条序列 $y$ 时，**仅第 $(2t-1, 2t)$ 这一对相邻 token 从当前策略 $\pi_\theta$ 采样，其余所有前缀 $y_{<2t-1}$ 和后缀 $y_{>2t}$ 均从旧策略 $\pi_0$ 采样**：
$$\tilde{\pi}_t^{\text{pair}}(y\mid x) = \left(\prod_{s=1}^{2t-2} \pi_0(y_s\mid x, y_{<s})\right) \pi_\theta(y_{2t-1}\mid x, y_{<2t-1})\pi_\theta(y_{2t}\mid x, y_{<2t}) \left(\prod_{s=2t+1}^{L} \pi_0(y_s\mid x, y_{<s})\right)$$

该估计器优化的替代目标为：
$$J_\theta^{\text{pair}} = \mathbb{E}_{x\sim\rho}\left[\sum_{t=1}^{L/2} \mathbb{E}_{y\sim\tilde{\pi}_t^{\text{pair}}(y\mid x)}[r(y\mid x)]\right]$$

### 推导
将每个 $\tilde{\pi}_t^{\text{pair}}(y\mid x)$ 写成旧策略 $\pi_0(y\mid x)$ 乘以该对 token 的重要性权重：
$$\frac{\tilde{\pi}_t^{\text{pair}}(y\mid x)}{\pi_0(y\mid x)} = \frac{\pi_\theta(y_{2t-1}\mid x, y_{<2t-1})\pi_\theta(y_{2t}\mid x, y_{<2t})}{\pi_0(y_{2t-1}\mid x, y_{<2t-1})\pi_0(y_{2t}\mid x, y_{<2t})}$$
记 $q_t(\theta) = \pi_\theta(y_{2t-1}\mid x, y_{<2t-1})\pi_\theta(y_{2t}\mid x, y_{<2t})$，对 $J_\theta^{\text{pair}}$ 求梯度并应用对数求导技巧 $\nabla_\theta q_t(\theta) = q_t(\theta)\nabla_\theta \log q_t(\theta)$：
$$\begin{aligned}
\nabla_\theta J_\theta^{\text{pair}} &= \mathbb{E}_{x\sim\rho}\left[\sum_{t=1}^{L/2} \mathbb{E}_{y\sim\pi_0(\cdot\mid x)}\left[\frac{\nabla_\theta q_t(\theta)}{\pi_0(y_{2t-1}\mid x, y_{<2t-1})\pi_0(y_{2t}\mid x, y_{<2t})}\,r(y\mid x)\right]\right] \\
&= \mathbb{E}_{x\sim\rho}\mathbb{E}_{y\sim\pi_0(\cdot\mid x)}\left[\sum_{t=1}^{L/2} \frac{q_t(\theta)}{\pi_0(y_{2t-1}\mid x, y_{<2t-1})\pi_0(y_{2t}\mid x, y_{<2t})}\,r(y\mid x)\,\nabla_\theta \log q_t(\theta)\right]
\end{aligned}$$
即精确还原式 (55)。

---

## 7. Problem (`think_about_importance_reweighting`): 三种 Off-policy 重加权策略的权衡

### 偏差–方差谱（Bias–Variance Spectrum）
1. **无重要性重加权（`none`）**：**方差最低，但偏差最大**。完全不修正旧分布 $\pi_0$ 与当前分布 $\pi_\theta$ 之间的偏移；随着 off-policy 步数增加，$\pi_\theta$ 离 $\pi_0$ 越来越远，梯度估计严重失真甚至训崩。
2. **PPO / GRPO 裁剪 Token 级重加权（`grpo`）**：**居中（低方差 + 中等偏差）**。把连乘拆成逐 token 权重 $w_t$ 并裁剪在 $[1-\epsilon, 1+\epsilon]$，既避免了长度指数级方差爆炸，又修正了一阶局部偏移；但忽略了前后缀分布偏移，且逐 token 独立裁剪会导致同一句内梯度碎片化。
3. **GSPO 裁剪序列级几何平均重加权（`gspo`）**：**序列级一致、低方差 + 折中偏差**。用几何平均 $s = \left(\prod_t w_t\right)^{1/L}$ 替代连乘并做整句级裁剪，避免了整句连乘的方差爆炸，又消除了逐 token 裁剪的不一致噪声（整条序列同进退）；代价是 $1/L$ 次幂和裁剪仍引入一定偏差（且天然自带长度归一化）。

### 各自的适用场景
- **无重加权（`none`）**：仅当 off-policy 程度很轻（如极小学习率或每批只更新 1–2 步，$\pi_\theta \approx \pi_0$）且追求最简实现与最低开销时。
- **PPO / GRPO（`grpo`）**：中等长度回答、需要细粒度控制单个异常 token（例如某个极低概率 token 突然暴涨）而不丢弃整条有用轨迹时。
- **GSPO（`gspo`）**：长思维链（长序列）、高 off-policy 倍率或大模型（如 MoE）场景下，逐 token 比率噪声大导致 GRPO 不稳定时，序列级几何平均裁剪通常更平稳。
