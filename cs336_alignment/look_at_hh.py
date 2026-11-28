import gzip
import json
import re
import random
from pathlib import Path
from collections import Counter

HH_files=["harmless-base","helpful-base","helpful-online","helpful-rejection-sampled"]
def parse_conversation(text:str):
    if len(re.findall(r"\n\nHuman:",text))!=1:
        return None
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
                example=json.loads(line)
                chosen=parse_conversation(example["chosen"])
                rejected=parse_conversation(example["rejected"])
                if chosen is None or rejected is None:
                    continue
                instruction_w,response_w=chosen
                instruction_l,response_l=rejected
                if instruction_w!=instruction_l:
                    continue
                dataset.append({"instruction":instruction_w,
                               "chosen":response_w,
                               "rejected":response_l,
                               "source":source})
    return dataset