import re
from typing import Any

def parse_gsm8k_response(model_output:str)->str:
    # 提取所有整数/小数/负数及千分位数字：-? 可选负号，\d+ 整数位，(?:,\d{3})* 零或多个紧贴的千分位，(?:\.\d+)? 可选小数位
    # 使用非捕获分组 (?:...) 让 re.findall 返回完整数字；正则默认贪婪匹配，断开后则构成numbers数组的不同元素
    numbers=re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?",model_output)
    if not numbers:
        return None
    result=numbers[-1].replace(",","")
    return result
