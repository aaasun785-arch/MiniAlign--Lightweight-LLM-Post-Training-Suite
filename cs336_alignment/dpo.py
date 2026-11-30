from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import PreTrainedTokenizerBase

# 基于当前文件绝对路径定位 prompt 模板，不受运行工作目录影响。__file__表示当前文件，.resolve()取绝对路径，.parent取父目录
ALPACA_PROMPT_PATH = Path(__file__).resolve().parent / "prompts_safety" / "alpaca_sft.prompt"

def per_instance_dpo_loss(lm:torch.nn.Module,
                          lm_ref:torch.nn.Module,
                          tokenizer:PreTrainedTokenizerBase,
                          beta:float,
                          prompt:str,
                          response_chosen:str,
                          response_rejected:str):
    # 读取模板文本并去除首尾空白符（如末尾换行）
    template=ALPACA_PROMPT_PATH.read_text(encoding="utf-8").strip()
    device=next(lm.parameters()).device
    ref_device=next(lm_ref.parameters()).device
    def tokenize(response):
        text=template.format(instruction=prompt,
                             response=response)
        # ids.shape=[1,L],分词并返回 PyTorch Tensor，add_special_tokens=True 自动添加默认特殊 token；取出 input_ids，形状为 (1, L)
        ids=tokenizer(text,return_tensors="pt",add_special_tokens=True)["input_ids"]
        # 检查末尾是否已有 EOS token，没有则手动补上（保证模型学会在结尾输出 EOS）
        if ids[0,-1].item()!=tokenizer.eos_token_id:
            eos=ids.new_tensor([[tokenizer.eos_token_id]])
            ids=torch.cat([ids,eos],dim=1)
        return ids
    chosen_ids=tokenize(response_chosen)
    rejected_ids=tokenize(response_rejected)
    def sequence_logprob(model,ids):
        inputs=ids[:,:-1]
        labels=ids[:,1:]
        logits=model(input_ids=inputs).logits

        log_probs=F.log_softmax(logits.float(),dim=-1)
        # gather 按 labels 取出目标 token 的 log_prob：(B, T, V) -> (B, T, 1)，squeeze(-1) 只压缩最后一维，变回二维 (B, T)
        token_log_probs=log_probs.gather(dim=-1,index=labels.unsqueeze(-1)).squeeze(-1)
        return token_log_probs.sum()
    chosen_logp=sequence_logprob(lm,chosen_ids.to(device))
    rejected_logp=sequence_logprob(lm,rejected_ids.to(device))
    with torch.inference_mode():
        ref_chosen_logp=sequence_logprob(lm_ref,chosen_ids.to(ref_device))
        ref_rejected_logp=sequence_logprob(lm_ref,rejected_ids.to(ref_device))

    policy_diff=chosen_logp-rejected_logp
    ref_diff=(ref_chosen_logp-ref_rejected_logp).to(device)
    loss=-F.logsigmoid(beta*(policy_diff-ref_diff))
    return loss