import re

def parse_mmlu_response(mmlu_example:dict,
                        mmlu_output:str)->str | None:
    # re.search 在文本任意位置查找，故短语前无需 \s*；is 与选项间用 \s* 兼容空格/换行且不捕获进分组；
    # \b 为单词边界（字母/数字/下划线与非单词字符的分界），确保只匹配独立字母 A/B/C/D，避免把 "Apple" 首字母误判为 A
    match=re.search(r"The correct answer is\s*([ABCD])\b",mmlu_output,flags=re.IGNORECASE)
    #r表示是原始字符串，不涉及转义
    if match is not None:
        return match.group(1).upper()#.group(0)是整个匹配的对象,括号内是捕获的对象，(1)表示第一个捕获的对象


    