# data_arguments

两个互相独立的小型 AI 工程实践项目放在同一个工作目录里，共用一套 Python 虚拟环境和同一个 SiliconFlow API Key：

- **SFT 数据增广与清洗**（`program_clean_data.py`）——调用大模型批量扩充指令微调样本，边生成边质检、去重、断点续跑。
- **本地 RAG 语义检索分类**（`program_rag_onlyhand.py`）——把 PDF 设定集切片、向量化，检索 Top-K 相关段落后交给大模型做分类。

另有一个 `test.py`，是 jieba 分词 + TF-IDF 的教学演示，不参与上面两条主流程。

## 目录结构

```
data_arguments/
├── program_clean_data.py          # 项目一：SFT 数据增广 + 质检 + 断点续存
├── program_rag_onlyhand.py        # 项目二：PDF 切片 + 向量检索 + LLM 分类
├── test.py                        # TF-IDF 分词实验（独立小脚本）
├── README.md                      # 本文件：总览
├── README_data_augmentation.md    # 项目一详细说明
├── README_rag_local.md            # 项目二详细说明
├── .env                           # SILICONFLOW_API_KEY（已被 git 忽略）
├── .gitignore
├── raw_samples1.csv               # 项目一输入：原始 SFT 样本
├── aug_samples1.csv               # 项目一输出：增广样本（运行后生成）
├── processed.json                 # 项目一输出：断点指纹记录（运行后生成）
├── result.jsonl                   # 项目一可选输出：JSONL 格式（当前被注释）
├── 艾尔登法环设定集_RAG版.pdf      # 项目二输入：知识库原文
└── chunks.jsonl                   # 项目二输出：切片 + 向量（运行后生成）
```

## 环境

- Windows + Python 3.13（虚拟环境在 `venv/`，由 `Python313` 创建）
- 已装：`torch 2.15.0`、`transformers 5.25.1`、`sentence-transformers 6.3.0`、`pdfplumber 0.11.11`、`numpy 2.5.5`、`requests 2.34.2`、`python-dotenv 1.2.4`、`scikit-learn 1.9.1`、`scipy 1.18.1`
- **尚未安装**：`pandas`、`tenacity`、`jieba`。跑项目一和 `test.py` 之前必须补上：

```powershell
.\venv\Scripts\Activate.ps1
pip install pandas tenacity jieba
```

补依赖后可用下面命令导出完整清单：

```powershell
pip freeze > requirements.txt
```

## 密钥配置

两个脚本都从 `.env` 读 `SILICONFLOW_API_KEY`，用的是同一个 Key：

```
SILICONFLOW_API_KEY=sk-xxxxxxxxxxxxxxxx
```

`.env` 已写进 `.gitignore`，不要把 Key 提交到仓库，也不要把 Key 贴进日志或截图。

## 快速开始

```powershell
cd C:\Users\EDY\Desktop\data_arguments
.\venv\Scripts\Activate.ps1

# 项目一：数据增广
python program_clean_data.py

# 项目二：RAG 分类（交互式，运行后输入待分类文本）
python program_rag_onlyhand.py
```

## 两个项目的共同约定

- **日志双通道**：控制台 + 文件（项目一 `run.log`，项目二 `simple_rag.log`），格式统一为「时间 [文件:行号] 级别 - 消息」。
- **网络调用都有兜底**：项目一用 `tenacity` 做 5 次固定间隔重试，项目二设置连接/读取双超时并检查状态码。
- **产物可增量**：项目一用 `processed.json` 记录已处理行指纹，项目二用 `chunks.jsonl` 缓存切片和向量，重复运行不重复付费。
- **本地离线推理**：项目二通过 `HF_HUB_OFFLINE=1` 强制走本地模型缓存（`%USERPROFILE%\.cache\huggingface\hub\models--BAAI--bge-base-zh-v1.5`），不联网下载权重。

## 常见问题

**中文乱码**：Windows 控制台若显示异常，先执行 `chcp 65001`，脚本内部读写统一用 `encoding="utf-8"`。

**`ModuleNotFoundError: pandas / tenacity / jieba`**：依赖没装进 `venv`，按上面「环境」一节补装，注意先激活虚拟环境再 pip。

**项目二报模型离线加载失败**：本地缓存缺失时，先临时去掉 `os.environ["HF_HUB_OFFLINE"]` 联网下载一次 BGE 模型，再恢复离线模式。

**API 返回 401 / 429**：401 是 Key 无效或 `.env` 没被读到；429 是限流，项目一会自动重试，项目二需要手动重跑。

各项目的输入输出字段、参数含义和已知限制见对应的详细 README。