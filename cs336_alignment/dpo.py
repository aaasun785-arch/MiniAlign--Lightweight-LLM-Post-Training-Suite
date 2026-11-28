from pathlib import Path
import torch
import torch.nn.functional as F
from transformers import PreTrainedTokenizerBase

ALPACA_PROMPT_PATH = Path(__file__).resolve().parent / "prompts_safety" / "alpaca_sft.prompt"

def per_instance_dpo_loss(lm:torch.nn.Module,
                          lm_ref:torch.nn.Module,
                          tokenizer:PreTrainedTokenizerBase,
                          beta:float,
                          prompt:str,
                          response_chosen:str,
                          response_rejected:str):
    template=ALPACA_PROMPT_PATH.read_text(encoding="utf-8").strip()
    device=next(lm.parameters()).device
    ref_device=next(lm_ref.parameters()).device
    def tokenize(response):
        text=template.format(instruction=prompt,
                             response=response)
        ids=tokenizer(text,return_tensors="pt",add_special_tokens=True)["input_ids"]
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