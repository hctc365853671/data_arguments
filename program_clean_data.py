import hashlib
import unicodedata

import pandas as pd
from dotenv import load_dotenv
import os,requests,re,logging,json
from tenacity import retry,stop_after_attempt,retry_if_exception_type,wait_fixed

#==============全局变量==============
load_dotenv()
ORIGINAL_DATA_PATH="./raw_samples1.csv"
AUG_DATA_PATH="./aug_samples1.csv"
AUG_DATA_JSONL="./result.jsonl"
PROCESSED_RECORD_PATH = "./processed.json"  # 断点记录文件
URL="https://api.siliconflow.cn/v1/chat/completions"
AUG_NUM=3
API_KEY=os.getenv("SILICONFLOW_API_KEY")
MODEL_NAME="Qwen/Qwen2.5-7B-Instruct"
TEMPERATURE=0.7
TIMEOUT=30

SYSTEM_PROMPT="""
你是数据集增广助手。
基于下面这条样本，生成{AUG_NUM}条新样本，输出严格JSON数组，不要多余解释、不要思考文字。
格式固定：[
        {{"instruction":"xxx","input":"xxx","output":"xxx"}},
        ]
"""
USER_PROMPT="""
原始样本：
instruction: {instruction_original}
input: {input_original}
output: {output_original}
"""

#=================创建日志==============
logger=logging.getLogger("sft")
logger.setLevel(logging.INFO)
if not logger.handlers:
    console_handler=logging.StreamHandler()
    console_handler.setLevel(logging.DEBUG)
    file_handler=logging.FileHandler("run.log",encoding="utf-8")
    console_handler.setLevel(logging.INFO)
    log_formatter = logging.Formatter(
        "%(asctime)s [%(filename)s:%(lineno)d] %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    console_handler.setFormatter(log_formatter)
    file_handler.setFormatter(log_formatter)
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
#==============工具函数==============
def clean_data(dp:pd.DataFrame):
    """数据清洗"""

    return dp

def deal_null_str(val):
    """处理空字符串"""
    if not pd.isna(val):
        return str(val).strip()
    return ""

def clean_response_json(result:str):
    """清洗llm按要求返回得数据"""
    logger.info("开始进行清洗llm按要求返回得数据")
    ismatch=re.search(r"```(?:json)?[ \t]*\r?\n?(.*?)\r?\n?```", result, flags=re.DOTALL|re.MULTILINE|re.IGNORECASE)
    if ismatch:
        return ismatch.group(1).strip()
    return result.strip()
    
def get_fingerprint(s: str):
    """生成归一化指纹，仅用于查重，不替代原始文本"""
    if not isinstance(s, str):
        return ""
    # Unicode标准化，解决组合字符同形不同码
    s = unicodedata.normalize("NFC", s)
    # 清除零宽隐形控制字符
    s = re.sub(r"[\u200b-\u200f\u2060]", "", s)
    # 全角空格转半角
    s = s.replace("　", " ")
    # 连续空白压缩为单个空格
    s = re.sub(r"\s+", " ", s)
    # 去除首尾空白
    s = s.strip()
    return s

def get_md5_fingerprint(s: str):
    """先跑上面全部归一清洗，再输出md5 hex字符串"""
    norm_str = get_fingerprint(s)
    if not norm_str:
        return ""
    return hashlib.md5(norm_str.encode("utf-8")).hexdigest()

def log_retry_state(retry_state):
    """before_sleep_log的参数,用于打印重试次数"""
    # attempt_number：当前是第几次尝试（首次=1，第一次重试=2，第二次重试=3）
    logger.info(f"【重试】第 {retry_state.attempt_number} 次尝试失败，准备等待后重试")
    # retry_state.outcome.exception() 可以拿到报错对象
    logger.info(f"异常：{retry_state.outcome.exception()}")

def get_source_row_fingerprint(instr: str, inp: str, out: str) -> str:
    """
    原始源行指纹（断点标记用）
    把 instruction + input + 原始output拼接，先归一化，再算md5
    """
    # 拼接分隔符用 |||，避免文本粘连混淆，比如 a+b 和 ab+
    combine_text = f"{instr}|||{inp}|||{out}"
    # 复用你已经写好的归一函数 get_fingerprint
    norm_text = get_fingerprint(combine_text)
    return hashlib.md5(norm_text.encode("utf-8")).hexdigest()

def load_processed_set():
    """
    加载已处理原始行指纹集合
    不存在文件 → 返回空集合
    存在 → json读取列表，转成set方便快速in判断
    """
    if not os.path.exists(PROCESSED_RECORD_PATH):
        return set()
    with open(PROCESSED_RECORD_PATH, "r", encoding="utf-8") as f:
        data_list = json.load(f)
    return set(data_list)

def save_processed_set(processed_set: set):
    """
    将已处理指纹集合保存到 processed.json
    json 不支持直接序列化 set，所以先转 list 再写入
    """
    with open(PROCESSED_RECORD_PATH, "w", encoding="utf-8") as f:
        json.dump(list(processed_set), f, ensure_ascii=False, indent=2)


def quality_data(json_result:list):
    """质检llm给的数据,归一化，去重"""
    # if not result_dict.get('instruction') and not result_dict.get('output'):
    #     return result_dict
    # seen_fp = set()
    # new_output = []
    # output_list=result_dict.get('output')
    # if not output_list:
    #     return  result_dict
    # for text in output_list:
    #     if not isinstance(text, str) or len(text) <= 8:
    #          continue
    #     fp = get_md5_fingerprint(text)
    #     if fp not in seen_fp:
    #         seen_fp.add(fp)
    #         new_output.append(text)
    # result_dict["output"] = new_output
    clean_result=[]
    seen_fp = set()
    for i in json_result:
        output_text = i.get("output")
        if not i.get('instruction') and not output_text:
            continue
        if not isinstance(output_text, str) or len(output_text.strip()) <= 8:
            continue
        md5_i=get_md5_fingerprint(output_text)
        if md5_i not in seen_fp:
            clean_result.append(i)
            seen_fp.add(md5_i)
    return clean_result
    
def dict_to_jsonl(result_dict:dict):
    """将dict转换为jsonl文件"""
    with open(AUG_DATA_JSONL,"a",encoding="utf-8") as f:
        f.write(json.dumps(result_dict,ensure_ascii=False)+"\n")

@retry(
    stop=stop_after_attempt(5),
    wait=wait_fixed(5),
    retry=retry_if_exception_type((requests.exceptions.RequestException, requests.exceptions.JSONDecodeError)),
    before_sleep=log_retry_state,
)
def original_data_request(question:str):
    """连接api进行数据增广"""
    logger.info("开始连接api进行数据增广")
    header={
        "Content-Type":"application/json",
        "Authorization":f"Bearer {API_KEY}",
    }
    messages=[
            {"role": "system", "content":SYSTEM_PROMPT.format(AUG_NUM=AUG_NUM)},
            {"role": "user", "content":question},
    ]
    payload={
        "model": MODEL_NAME,
        "messages":messages,
        "temperature":TEMPERATURE,
    }
    rs=requests.post(url=URL,headers=header,json=payload,timeout=TIMEOUT)
    rs.raise_for_status()
    result=rs.json()['choices'][0]['message']['content']
    clean_result=json.loads(clean_response_json(result))
    logger.debug(f"llm回复:{clean_result}")
    return clean_result


#============主业务逻辑层============
def main():
    try:
        processed_set = load_processed_set()
        logger.info(f"加载断点记录，已完成原始样本数量：{len(processed_set)}")

        original_pd=pd.read_csv(ORIGINAL_DATA_PATH,encoding='utf-8')
        #---------数据清洗---------
        original_pd=clean_data(original_pd)
        for row in original_pd.itertuples(index=False):
            try:
                instruction_original=deal_null_str(row.instruction)
                input_original= deal_null_str(row.input)
                output_original=deal_null_str(row.output)
                row_fp = get_source_row_fingerprint(instruction_original, input_original, output_original)
                if row_fp in processed_set:
                    logger.info(f"跳过已处理原始样本：instruction={instruction_original[:30]}...")
                    continue
                user_prompt=USER_PROMPT.format(
                    instruction_original=instruction_original,
                    input_original=input_original,
                    output_original=output_original,
                )
                clean_result_original=original_data_request(user_prompt)
                #----------质检llm返回数据------------
                clean_result_original=quality_data(clean_result_original)
                clean_result = []
                for out_text in clean_result_original:
                    clean_result.append({
                        "instruction": out_text["instruction"],
                        "input": out_text["input"],
                        "output": out_text['output']
                })
                
                if not clean_result:
                    logger.warning(f"本条增广过滤后无有效样本，跳过：{instruction_original}")
                    processed_set.add(row_fp)
                    save_processed_set(processed_set)
                    continue
                #------------持久化jsonl或者csv------
                # for i in clean_result:
                #     dict_to_jsonl(i)
                aug_dp=pd.DataFrame(clean_result)
                
                #---------使用追加数据的方式，防止断线前面白跑
                file_exist=os.path.exists(AUG_DATA_PATH)
                aug_dp.to_csv(
                    AUG_DATA_PATH,
                    encoding="utf-8",
                    header=not file_exist,
                    index=False,
                    mode="a"
                )
                processed_set.add(row_fp)
                save_processed_set(processed_set)
            except Exception as e:
                logger.error(f"单行处理异常：{e}", exc_info=True)
        logger.info(f"已经导出文件路径:{AUG_DATA_PATH}")
    except Exception as e:
        logger.error(f"异常：{e}", exc_info=True)


#=============测试===============
if __name__=="__main__":
    # print(deal_null_str("123"))
    # print(clean_response_json(r"```json {12345}```"))
    main()
    pass