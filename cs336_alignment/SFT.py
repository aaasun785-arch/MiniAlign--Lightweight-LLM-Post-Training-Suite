import torch
import json
from pathlib import Path
from torch.utils.data import Dataset,DataLoader
import random

from xopen import xopen

ALPACA_PROMPT_PATH = Path(__file__).resolve().parent / "prompts_safety" / "alpaca_sft.prompt"

class SFT_dataset(Dataset):
    def __init__(self,tokenizer,dataset_path,seq_length,shuffle):
        super().__init__()
        self.seq_length=seq_length
        with open(ALPACA_PROMPT_PATH,"r",encoding="utf-8") as f:
            template=f.read()
        documents=[]
        # "rt" = 只读(r) + 文本模式(t)，确保 xopen 打开 .gz 等压缩文件时每行也以 str（而非 bytes）读出
        with xopen(dataset_path,"rt")as f:
            for line in f:
                example=json.loads(line)
                text=template.format(instruction=example["prompt"].strip(),
                                     response=example["response"].strip()).strip()
                documents.append(text)

        # 在拼接打包前随机打乱文档顺序，避免相邻同主题样本总是落入同一个 seq_length 窗口
        if shuffle:
            random.shuffle(documents)
        all_tokens=[]
        
        for document in documents:
            token_ids = tokenizer.encode(document)

            # Sequence Packing：用 extend 将 list[int] 展平拼成一维长序列，append 追加单个 eos_token_id 分隔文档（零 padding）
            all_tokens.extend(token_ids)
            all_tokens.append(tokenizer.eos_token_id)
            
        # 一维连续 token 流 [doc1..., <eos>, doc2..., <eos>, ...]，不要求各文档等长
        self.tokens=torch.tensor(all_tokens,dtype=torch.long)
    def __len__(self):
        # -1 为 labels 右移 1 位留出空间；向下整除 // 丢弃末尾凑不够 seq_length 的零头，保证每块等长
        return (len(self.tokens)-1)//self.seq_length
    def __getitem__(self, i):
        # 按固定长度 seq_length 切块（可能跨文档，由 <eos> 分隔），后续 DataLoader 堆叠成 (batch_size, seq_length)
        start=i*self.seq_length
        end=start+self.seq_length
        input_ids=self.tokens[start:end]
        labels=self.tokens[start+1:end+1]
        return {"input_ids":input_ids,
                "labels":labels}

def iterate_batches(dataset,
                    batch_size,
                    shuffle):
    return DataLoader(dataset,batch_size=batch_size,shuffle=shuffle)
    #Dataloader会把batch_size的长度为seq_length的切片自动堆叠   