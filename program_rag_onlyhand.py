import json
import logging
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
import requests
import pdfplumber
import numpy as np
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, util

#=================配置层=================
load_dotenv()
model = SentenceTransformer("BAAI/bge-base-zh-v1.5", device="cpu")
PDF_PATH="./艾尔登法环设定集_RAG版.pdf"
CHUNKS_JSONL="./chunks.jsonl"
API_KEY=os.getenv("SILICONFLOW_API_KEY")
API_URL="https://api.siliconflow.cn/v1/chat/completions"
MODEL_NAME="Qwen/Qwen3-8B"
TEMPERATURE=0.5
RELEVANT_ENTRIES=5
PROMPT="""
    用户输入得内容:{text},
    上下文信息:{context},
    请根据用户输入的内容和上下文信息，对用户输入的内容进行分类，并输出分类结果
"""


#=================创建日志==============
logger=logging.getLogger("simple_rag")
logger.setLevel(logging.INFO)
if not logger.handlers:
    console_handler=logging.StreamHandler()
    console_handler.setLevel(logging.DEBUG)
    file_handler=logging.FileHandler("simple_rag.log",encoding="utf-8")
    log_formatter = logging.Formatter(
        "%(asctime)s [%(filename)s:%(lineno)d] %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    console_handler.setFormatter(log_formatter)
    file_handler.setFormatter(log_formatter)
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

#=================工具函数层=================


def load_pdf_to_text(path:str):
    """通过pdfplumber加载pdf文件，并转换为文本"""
    logger.info(f"开始加载pdf文件{path}")
    with pdfplumber.open(path) as pdf:
        text=""
        for page in pdf.pages:
            text+=page.extract_text()
    return text

def chunk_text(text:str,chunk_size:int=100,chunk_overlap:int=20):
    """切割文本，并返回切割后的文本列表"""
    logger.info("开始切割文本")
    chunks=[]
    i=0
    while i<len(text):
        chunk=text[i:i+chunk_size]
        chunks.append(chunk)
        i+=chunk_size-chunk_overlap
    return chunks

def chunk_text_to_jsonl(chunks:list,emmbeding_arry:np.ndarray):
    """ 将切割后的文本列表转换为jsonl格式"""
    logger.info("开始将切割后的文本列表转换为jsonl格式")
    jsonl=[]
    for i,chunk in enumerate(chunks):
        jsonl.append({"text":chunk,"emmbeding":emmbeding_arry[i].tolist()})
    with open(CHUNKS_JSONL,"a",encoding="utf-8") as f:
        for line in jsonl:
            f.write(json.dumps(line,ensure_ascii=False)+"\n")

def load_jsonl_to_chunks(path:str):
    """将jsonl文件加载为文本列表"""
    logger.info("开始将jsonl文件加载为文本列表")
    chunks=[]
    emmbeding_list=[]
    with open(path,"r",encoding="utf-8") as f:
        for line in f:
            chunk=json.loads(line)
            chunks.append(chunk["text"])
            emmbeding_list.append(np.array(chunk["emmbeding"],dtype=np.float32))
    return chunks,emmbeding_list
def get_embedding_list(chunks:list):
    """获取文本列表的embedding列表"""
    logger.info("开始获取文本列表的embedding列表")
    return model.encode(chunks,normalize_embeddings=True,convert_to_numpy=True)

def get_emmbeding(text:str):
    """获取文本的embedding"""
    return model.encode(text,normalize_embeddings=True,convert_to_numpy=True)   

def get_chunks_and_emmbeding():
    """获取切割后的文本列表"""
    if not os.path.exists(CHUNKS_JSONL):#如果chunks.jsonl文件不存在，则执行以下代码
        logger.info("chunks.jsonl文件不存在，开始执行pdf转jsonl")
        text=load_pdf_to_text(PDF_PATH)
        chunks=chunk_text(text)
        emmbeding_list=get_embedding_list(chunks)
        chunk_text_to_jsonl(chunks,emmbeding_list)
    else:
        logger.info("chunks.jsonl文件存在，开始加载chunks.jsonl文件")
        chunks,emmbeding_list=load_jsonl_to_chunks("chunks.jsonl")
    
    return chunks,emmbeding_list

def get_content(emmbeding_list,text:str):
    """获取与文本最相似的RELEVANT_ENTRIES条chunk"""
    logger.info("开始获取与文本最相似的RELEVANT_ENTRIES条chunk")
    text_embedding=get_emmbeding(text)
    scores=util.semantic_search(text_embedding, emmbeding_list, top_k=RELEVANT_ENTRIES)
    return scores
    

def get_respon_rag(text:str,context:str):
    """调用rag接口，获取响应"""
    header={
    "Content-Type":"application/json",
    "Authorization":f"Bearer {API_KEY}"
    }
    messages=[
        {"role":"system","content":"你是一个RAG分类器，请将以下文本进行分类，并输出分类结果：\n\n"},
        {"role":"user","content":PROMPT.format(context=context,text=text)}

    ]
    pyload={
        "model":MODEL_NAME,
        "messages":messages,
        "temperature":TEMPERATURE,
    }
    logger.info("开始调用rag接口，获取响应")
    # 添加超时参数，连接超时10秒，读取超时30秒
    response=requests.post(API_URL,json=pyload,headers=header, timeout=(10, 30))
    if response.status_code==200:
        return response.json()["choices"][0]["message"]["content"]
    else:
        logger.error(f"rag接口调用失败，错误码：{response.status_code},错误信息：{response.text}")



#============主业务逻辑层============
def main():
    try:
        logger.info("开始执行主业务逻辑")
        chunks,emmbeding_list=get_chunks_and_emmbeding()
        input_text=input("请输入文本：")
        scores=get_content(emmbeding_list,input_text)
        index_chunks=[i['corpus_id'] for i in scores[0]]
        relevant_chunks=[chunks[i] for i in index_chunks]
        content="\n".join(relevant_chunks)
        response=get_respon_rag(input_text,content)
        print(response)
    except Exception as e:
        logger.error(f"主业务逻辑执行失败，错误信息：{e}")

#=============测试===============
if __name__=="__main__":
    main()
    pass