# 延迟求值类型注解：兼容低版本 Python 使用 list[str]、X | None 等新语法，并避免前向引用问题
from __future__ import annotations
import torch
# PreTrainedModel 是所有 HF 具体模型（如 Olmo2ForCausalLM）的基类，适合做类型注解；AutoModelForCausalLM 只是加载模型的工厂类
from transformers import PreTrainedModel,PreTrainedTokenizerBase
from typing import Callable,Literal

def tokenize_prompt_and_output(
        prompt_strs:list[str],
        output_strs:list[str],
        tokenizer:PreTrainedTokenizerBase,
)->dict[str,torch.Tensor]:#torch.tensor是工厂函数（即普通的传参返回值的函数），torch.Tensor是类
    pad_token_id=(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
    # prompt 与 output 分开分词后再拼接，设 add_special_tokens=False 避免在 output 开头多插 BOS 等特殊 token
    prompt_ids_list=[
        tokenizer.encode(p,add_special_tokens=False) for p in prompt_strs
    ]
    output_ids_list=[
        tokenizer.encode(o,add_special_tokens=False) for o in output_strs
    ]
    concat_list=[p+o for p,o in zip(prompt_ids_list,output_ids_list)]
    max_len=max(len(ids)for ids in concat_list)
    batch_size=len(concat_list)

    # 先创建全为 pad_token_id 的底板张量 (B, max_len)，后续将不同长度的样本写入左侧，右侧自动保持 padding
    full_ids=torch.full((batch_size,max_len),pad_token_id,dtype=torch.long)
    # 先全置 False(0)，prompt 和右侧 padding 都不算 loss，后面只把 response 区间置为 True(1)
    response_mask=torch.zeros((batch_size,max_len-1),dtype=torch.bool)

    for i, (p_ids,o_ids,concat_ids) in enumerate(
        zip(prompt_ids_list,output_ids_list,concat_list)
    ):
        # 将第 i 条样本的一维 concat_ids 写入 full_ids 第 i 行前 len(concat_ids) 列，右侧剩余部分保持 pad_token_id
        full_ids[i,:len(concat_ids)]=torch.tensor(concat_ids,dtype=torch.long)
        start=max(0,len(p_ids)-1)
        end=len(p_ids)+len(o_ids)-1
        if end>start:
            response_mask[i,start:end]=True
    return{
        "input_ids":full_ids[:,:-1],
        "labels":full_ids[:,1:],
        "response_mask":response_mask
    }

def get_response_log_probs(
        model:PreTrainedModel,
        input_ids:torch.Tensor,
        labels:torch.Tensor,
        return_token_entropy:bool=False
)->dict[str,torch.Tensor]: # 返回 {"log_probs": (B, S)}，若 return_token_entropy=True 还包含 {"token_entropy": (B, S)}
    logits=model(input_ids).logits #[B,S,V]
    log_probs_all=torch.nn.functional.log_softmax(logits,dim=-1)
    # gather 要求 index 与 input 维度数相同：labels (B,S) -> unsqueeze(-1) (B,S,1) -> gather 取词表维 (B,S,1) -> squeeze(-1) (B,S)
    log_probs=torch.gather(log_probs_all,dim=-1,index=labels.unsqueeze(-1)).squeeze(-1)

    result:dict[str,torch.Tensor]={"log_probs":log_probs}
    if return_token_entropy:
        probs=torch.exp(log_probs_all)
        # 计算每个位置下一 token 分布的信息熵 H = -sum_v p(v)*log p(v)，沿词表维 V 求和得 (B,S)，用于监控探索度/熵塌缩
        token_entropy=-(probs*log_probs_all).sum(dim=-1)
        result["token_entropy"]=token_entropy
    return result

# 批量阅卷器：对 B*G 条 rollout 回答逐条打分，返回 1D 张量 raw_rewards (B*G,) 和均值统计字典
def compute_rollout_rewards(
        # 单条评分函数：输入 (模型回答, 标准答案)，返回 {"format_reward", "answer_reward", "reward"}
        reward_fn:Callable[[str,str],dict[str,float]],#可调用对象，最常见的是函数
        rollout_responses:list[str],
        # 每道题的标准答案按 group_size 重复展开后的列表，长度 B*G，便于与 rollout_responses 一一配对
        repeated_ground_truths:list[str]
)->tuple[torch.Tensor,dict[str,float]]:
    scores=[
        reward_fn(resp,gt)
        for resp,gt in zip(rollout_responses,repeated_ground_truths)
    ]
    #reward_fn返回：{"format_reward": 0.0, "answer_reward": 0.0, "reward": 0.0}
    # 抽出每条回答的总分，组成 1D Tensor，形状 (B*G,)，后续再按 group_size 分组归一化
    raw_rewards=torch.tensor(
        [s["reward"]for s in scores],dtype=torch.float32
    )
    n=len(scores)
    mathdata={
        "mean_reward":raw_rewards.mean().item() if n >0 else 0.0,
        "mean_format_reward":(
            sum(s["format_reward"] for s in scores )/n if n >0 else 0.0
        ),
        "mean_answer_reward":(
            sum(s["answer_reward"] for s in scores)/n if n>0 else 0.0
        )
    }
    return raw_rewards,mathdata

def compute_group_normalized_rewards(
        raw_rewards:torch.Tensor,
        group_size:int,
        # Literal 用于在类型注解中限定参数只能取列出的固定字面量值
        baseline:Literal["mean","none"]="mean",
        advantage_eps:float=1e-6,
        advantage_normalizer:Literal["std","none","mean"]="std"
)->tuple[torch.Tensor,dict[str,float]]:
    # .view(-1, group_size) 将 1D (B*G,) 重塑为 2D (B, G)，每行对应同一道题的 G 个回答，-1 自动推算题目数 B
    rewards=raw_rewards.to(torch.float32).view(-1,group_size)
    group_mean=rewards.mean(dim=-1,keepdim=True)
    # 沿最后一维按题计算默认无偏样本标准差（分母 G-1），keepdim=True 保持 (B, 1) 便于广播计算 A=(r-mu)/(std+eps)
    group_std=rewards.std(dim=-1,keepdim=True)
    #reward-u/group_metrics+eps
    if baseline=="mean":
        advantages=rewards-group_mean
    elif baseline=="none":
        advantages=rewards
    else:
        raise NotImplementedError(f"Unsupported baseline{baseline}")

    if advantage_normalizer=="std":
        advantages=advantages/(group_std+advantage_eps)
    elif advantage_normalizer=="mean":
        advantages=advantages/(group_mean+advantage_eps)
    elif advantage_normalizer=="none":
        pass
    else:
        raise NotImplementedError(f"Unsupported advantage_normalizer{advantage_normalizer}")

    # 组内归一化后拍扁回 1D (B*G,)，每条回答对应 1 个标量 advantage（不是按 token 长度 S 展开）
    advantages=advantages.view(-1)
    metadata={
        # 不传 dim 会对整个张量的所有元素聚合为 0 维标量（全局统计），再用 .item() 转成 Python float
        #raw_reward本来就是一维tensor
        "mean_raw_reward":raw_rewards.mean().item(),
        "std_raw_reward":raw_rewards.std().item()if raw_rewards.numel()>1 else 0.0,
        "min_raw_reward":raw_rewards.min().item(),
        "max_raw_reward":raw_rewards.max().item(),
        "mean_advantage":advantages.mean().item()
    }
    return advantages,metadata

def compute_policy_gradient_loss(
        raw_rewards_or_advantages:torch.Tensor,
        policy_log_probs:torch.Tensor,
        importance_reweighting_method:Literal["none","noclip","grpo","gspo"]="none",
        old_log_probs:torch.Tensor | None = None,
        response_mask:torch.Tensor | None = None,
        cliprange:float | None = None,
)->tuple[torch.Tensor,dict[str,torch.Tensor]]:
    advantages=raw_rewards_or_advantages
    # 每条回答只有 1 个标量 advantage (B,)，升维为 (B, 1) 以便与 policy_log_probs (B, S) 沿 token 维广播相乘
    #这里的B其实就是之前的B*S
    if advantages.ndim==1:
        advantages=advantages.unsqueeze(-1)
    
    metadata:dict[str,torch.Tensor]={}

    # importance_reweighting_method 区分 on-policy("none") 与 off-policy("noclip"/"grpo"/"gspo")
    if importance_reweighting_method=="none":
        # (B, 1)*(B, S)->(B, S)；RL 中用 advantages 作为权重（A>0 提高概率、A<0 降低概率），加负号转为最小化 loss
        per_token_loss=-advantages*policy_log_probs
        return per_token_loss,metadata
    # old_log_probs 记录采样时的旧策略 log pi_0，off-policy 多步更新时用于修正过时样本的偏差与限制更新幅度
    if old_log_probs is None:
        raise ValueError("old_log_probs is required for off-policy reweighting.")
    if importance_reweighting_method=="noclip":
        # 重要性权重 w_t = pi_theta / pi_0 = exp(log pi_theta - log pi_0)，对数空间相减再 exp 更数值稳定
        ratio=torch.exp(policy_log_probs-old_log_probs)
        per_token_loss=-advantages*ratio
        return per_token_loss,metadata
    if cliprange is None:
        raise ValueError("cliprange is required for grpo&gspo")

    # PPO/GRPO token 级裁剪：A>0 时 ratio>1+eps 截断梯度，A<0 时 ratio<1-eps 截断梯度；取 minimum 自动覆盖正负两种情况
    if importance_reweighting_method == "grpo":
        # GRPO 逐 token 独立计算 ratio (B, S)，不像 GSPO 那样先对序列求平均
        ratio = torch.exp(policy_log_probs - old_log_probs)
        unclipped = advantages * ratio
        clipped = advantages * torch.clamp(ratio, 1.0 - cliprange, 1.0 + cliprange)
        per_token_loss = -torch.minimum(unclipped, clipped)
        # bool -> 浮点 0.0/1.0，便于后续与 mask 相乘并求和统计 clip_fraction
        is_clipped = (clipped < unclipped).to(policy_log_probs.dtype)
        metadata["is_clipped"] = is_clipped
        return per_token_loss, metadata

    # GSPO 序列级裁剪：用整条序列的几何平均重要性权重 s = exp(mean(log_ratio)) 替代逐 token ratio，再做同样裁剪并广播回 (B, S)
    if importance_reweighting_method=="gspo":
        log_ratio=policy_log_probs-old_log_probs
        if response_mask is not None:
            # bool mask 转为同精度浮点 0.0/1.0，便于与 log_ratio 相乘及做浮点除法
            mask_f=response_mask.to(policy_log_probs.dtype)
            # 只对有效 response token 的 log_ratio 求均值 (B, 1)；clamp(min=1.0) 防止全 0 mask 导致除以 0
            seq_log_ratio=(log_ratio*mask_f).sum(dim=-1,keepdim=True)/(
                mask_f.sum(dim=-1,keepdim=True).clamp(min=1.0)
            )
        else:
            seq_log_ratio=log_ratio.mean(dim=-1,keepdim=True)

        seq_ratio=torch.exp(seq_log_ratio)
        unclipped=advantages*seq_ratio
        clipped=advantages*torch.clamp(
            seq_ratio,1.0-cliprange,1.0+cliprange
        )
        seq_loss=-torch.minimum(unclipped,clipped)
        # 将序列级 loss (B, 1) 广播视图为 (B, S)（不额外拷贝显存），与其它方法的输出形状保持一致
        per_token_loss=seq_loss.expand_as(policy_log_probs)
        is_clipped=(clipped<unclipped).to(policy_log_probs.dtype).expand_as(policy_log_probs)
        metadata["is_clipped"]=is_clipped
        return per_token_loss,metadata
    raise NotImplementedError(f"Unsupported importance_reweighting_method:{importance_reweighting_method}")

def aggregate_loss_across_microbatch(
        per_token_policy_gradient_loss:torch.Tensor,
        mask:torch.Tensor,
        loss_normalization:Literal["sequence","constant"]="sequence",
        normalization_constant:int | None=None
)->torch.Tensor:
    mask_f=mask.to(per_token_policy_gradient_loss.dtype)
    # 屏蔽 prompt 和 padding 位置，只对模型生成的有效 response token 计算 loss
    masked_loss=per_token_policy_gradient_loss*mask_f

    if loss_normalization=="sequence":
        #计算只针对有效response token的平均值
        per_seq_loss=masked_loss.sum(dim=-1)/mask_f.sum(dim=-1).clamp(min=1.0)
        return per_seq_loss.mean()

    if loss_normalization=="constant":
        if normalization_constant is None:
            raise ValueError("constant must be provided")
        return masked_loss.sum()/normalization_constant
    raise NotImplementedError(f"Unsuppoted loss_normalization{loss_normalization}")

def grpo_train_step(
        model:torch.nn.Module,
        tokenizer:PreTrainedTokenizerBase,
        optimizer:torch.optim.Optimizer,
        gradient_accumulation_steps:int,
        max_grad_norm:float | None,
        reward_fn:Callable[[str,str],dict[str,float]],
        repeated_prompts:list[str],
        rollout_responses:list[str],
        repeated_ground_truths:list[str],
        group_size:int,
        baseline:Literal["mean","none"]="mean",
        advantage_eps:float=1e-6,
        advantage_normalizer:Literal["std","none","mean"]="std",
        importance_reweighting_method:Literal["none","noclip","grpo","gspo"]="none",
        old_log_probs:torch.Tensor | None=None,
        cliprange:float | None=None,
        loss_normalization:Literal["sequence","constant"]="sequence",
        normalization_constant:int | None=None,
)->tuple[torch.Tensor,dict[str,torch.Tensor | float]]:
    device=next(model.parameters()).device
    total_batch_size=len(repeated_prompts)

    #1.reward&advantages
    raw_rewards,reward_meta=compute_rollout_rewards(
        reward_fn=reward_fn,
        rollout_responses=rollout_responses,
        repeated_ground_truths=repeated_ground_truths,
        )
    advantages,adv_meta=compute_group_normalized_rewards(
        raw_rewards=raw_rewards,
        group_size=group_size,
        baseline=baseline,
        advantage_eps=advantage_eps,
        advantage_normalizer=advantage_normalizer
    )

    #2.tokenization
    tokenized=tokenize_prompt_and_output(
        prompt_strs=repeated_prompts,
        output_strs=rollout_responses,
        tokenizer=tokenizer
    )
    input_ids_all=tokenized["input_ids"]
    labels_all=tokenized["labels"]
    mask_all=tokenized["response_mask"]

    #3.剪枝 zero-advantage sample：找出 advantage != 0 的样本下标并压成 1D，跳过梯度恒为 0 的样本
    active_indices=torch.nonzero(advantages!=0,as_tuple=False).squeeze(-1)

    optimizer.zero_grad(set_to_none=True)

    if active_indices.numel()==0:
        zero_loss=torch.tensor(0.0,device=device)
        metadata:dict[str,torch.Tensor | float]={
            **reward_meta,
            **adv_meta,
            "grad_norm":0.0,
            "token_entropy":0.0,
            "clip_fraction":0.0,
            "active_fraction":0.0
        }
        return zero_loss,metadata

    # 按 gradient_accumulation_steps 拆分 microbatch：每次前向/反向只驻留小批次激活值并在 backward 后立即释放，
    # 梯度则原地累加到 param.grad，从而以时间换空间大幅降低峰值显存
    microbatch_size=max(1,total_batch_size//gradient_accumulation_steps)
    total_loss=torch.tensor(0.0,device=device)
    # 跨 microbatch 分别累加分子/分母，用于计算整个 step 精确的全局平均 token_entropy 与 clip_fraction
    entropy_sum=0.0
    entropy_tokens=0.0
    clipped_sum=0.0
    clipped_tokens=0.0

    for start in range(0,active_indices.numel(),microbatch_size):
        mb_idx=active_indices[start:start+microbatch_size]
        # PyTorch 高级索引：按 1D 样本下标 mb_idx 从第 0 维同步取出该 microbatch 对应的各张量并搬到 GPU
        mb_input_ids=input_ids_all[mb_idx].to(device)
        mb_labels=labels_all[mb_idx].to(device)
        mb_adv=advantages[mb_idx].to(device)
        mb_mask=mask_all[mb_idx].to(device)
        mb_old_log_probs=(
            old_log_probs[mb_idx].to(device) if old_log_probs is not None else None
        )

        out=get_response_log_probs(
            model=model,
            input_ids=mb_input_ids,
            labels=mb_labels,
            return_token_entropy=True
        )
        mb_log_probs=out["log_probs"]
        mb_entropy=out["token_entropy"]

        per_token_loss,loss_meta=compute_policy_gradient_loss(
            raw_rewards_or_advantages=mb_adv,
            policy_log_probs=mb_log_probs,
            importance_reweighting_method=importance_reweighting_method,
            old_log_probs=mb_old_log_probs,
            cliprange=cliprange,
            response_mask=mb_mask
        )
        mb_loss=aggregate_loss_across_microbatch(
            per_token_policy_gradient_loss=per_token_loss,
            mask=mb_mask,
            loss_normalization=loss_normalization,
            normalization_constant=normalization_constant
        )

        #梯度累积之后要再求均值
        if loss_normalization=="sequence":
            mb_loss=mb_loss*(mb_idx.numel()/total_batch_size)
        mb_loss.backward()
        # 必须 detach() 脱离计算图，否则 total_loss 会持有旧 microbatch 的计算图导致激活值无法释放、显存暴涨
        total_loss=total_loss+mb_loss.detach()

        # 纯统计指标：detach 脱离计算图并转 fp32 防止半精度累加误差，乘 mask_f 仅统计有效 response token
        mask_f=mb_mask.to(torch.float32)
        entropy_sum+=(mb_entropy.detach().to(torch.float32)*mask_f).sum().item()
        entropy_tokens+=mask_f.sum().item()

        if "is_clipped" in loss_meta:
            clipped_sum+=(
                loss_meta["is_clipped"].detach().to(torch.float32)*mask_f
            ).sum().item()
            clipped_tokens+=mask_f.sum().item()

    # 全局梯度 L2 范数裁剪：防止梯度爆炸把参数更新坏，同时返回裁剪前的梯度范数用于日志监控
    if max_grad_norm is not None:
        grad_norm=torch.nn.utils.clip_grad_norm_(
            model.parameters(),max_grad_norm
        ).item()
    else:
        grad_norm=sum(
            p.grad.detach().data.norm(2).item()**2
            for p in model.parameters()
            if p.grad is not None
        )**0.5

    # 所有 microbatch 的梯度已在各参数的 param.grad 中原地累加完毕，此时统一更新一次权重（而非每个 microbatch 更新）
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    metadata={
        **reward_meta,
        **adv_meta,
        "grad_norm":grad_norm,
        "token_entropy":entropy_sum/max(entropy_tokens,1.0),
        "clip_fraction":clipped_sum/max(clipped_tokens,1.0),
        "active_fraction":active_indices.numel()/total_batch_size
    }
    return total_loss,metadata