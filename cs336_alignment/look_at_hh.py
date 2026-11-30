import gzip
import json
import re
import random
from pathlib import Path
from collections import Counter

HH_files=["harmless-base","helpful-base","helpful-online","helpful-rejection-sampled"]
def parse_conversation(text:str):
    # findall 找出所有局部匹配返回 list（这里用于计数）；fullmatch 要求整串从头到尾完全匹配并返回 Match 对象（或 None）
    if len(re.findall(r"\n\nHuman:",text))!=1:
        return None
    # \s* 匹配任意空白（空格/换行/制表符）；DOTALL 让 . 也能匹配换行符；
    # (.*?) 中 ? 跟在量词 * 后表示非贪婪匹配（尽量少吃，遇首个 "\n\nAssistant:" 即停），(.*) 贪婪捕获剩余全部作为回答
    match=re.fullmatch(r"\s*Human:\s*(.*?)\n\nAssistant:\s*(.*)",text,flags=re.DOTALL)
    if match is None:
        return None
    instruction=match.group(1).strip()
    response=match.group(2).strip()
    return instruction,response

def load_hh(data_dir="data/hh"):
    dataset=[]
    for source in HH_files:
        path=Path(data_dir)/f"{source}.jsonl.gz"
        with gzip.open(path,"rt",encoding="utf-8") as f:
            for line in f:
                # jsonl 文件每行是一个独立 JSON 字符串，json.loads 将其解析为 Python dict
                # json 常用 4 个函数：loads(str->obj) / dumps(obj->str) / load(file->obj) / dump(obj->file)
                example=json.loads(line)
                chosen=parse_conversation(example["chosen"])
                rejected=parse_conversation(example["rejected"])
                if chosen is None or rejected is None:
                    continue
                # 元组解包：将 parse_conversation 返回的 (instruction, response) 拆给两个变量（_w=winner, _l=loser）
                instruction_w,response_w=chosen
                instruction_l,response_l=rejected
                if instruction_w!=instruction_l:
                    continue
                dataset.append({"instruction":instruction_w,
                               "chosen":response_w,
                               "rejected":response_l,
                               "source":source})
    return dataset