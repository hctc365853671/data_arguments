# 本地 RAG 语义检索分类（program_rag_onlyhand.py）

把一份 PDF 设定集切成小块、用本地 BGE 模型编码成向量并缓存，运行时根据用户输入检索最相关的 5 个片段，拼成上下文交给大模型回答或分类。**不依赖向量数据库**，向量直接存在 JSONL 里，用 NumPy 数组做余弦相似度检索，适合几千条以内的知识库。

## 流程

```
首次运行                         再次运行
   │                                │
   ▼                                ▼
pdfplumber 逐页 extract_text    读取 chunks.jsonl
   │                                │
   ▼                                │
滑动窗口切片 100 字 / 重叠 20 字     │
   │                                │
   ▼                                │
BAAI/bge-base-zh-v1.5 编码（CPU）   │
   │                                │
   └──── 写入 chunks.jsonl ─────────┘
                     │
                     ▼
        用户输入 → 编码 → semantic_search Top-5
                     │
                     ▼
        拼接 5 段上下文 + 原始问题 → Qwen3-8B 分类
                     │
                     ▼
              控制台打印结果
```

## 输入

- `艾尔登法环设定集_RAG版.pdf`：知识库原文，当前约 73 KB，是《艾尔登法环》世界观整理的 RAG 友好版资料。
- 运行时终端输入的待分类文本（`input("请输入文本：")`），一问一答，不做多轮。

换成自己的 PDF 只需改 `PDF_PATH`，同时删掉旧的 `chunks.jsonl`，否则脚本会认为缓存有效而继续用旧向量。

## 输出

- `chunks.jsonl`：每行一个片段，结构为 `{"text": "...", "emmbeding": [...]}`。当前约 119 行。向量以明文数组存储，文件体积会比原文大不少。
- `simple_rag.log`：运行日志，含 PDF 加载、切片、编码、检索、接口调用和错误信息。
- 控制台：模型返回的分类结果。

## 关键参数

| 变量 | 当前值 | 作用 |
| --- | --- | --- |
| `model` | `BAAI/bge-base-zh-v1.5`，`device="cpu"` | 中文语义向量模型，768 维 |
| `chunk_size` / `chunk_overlap` | 100 / 20 | 按字符滑动窗口切片 |
| `RELEVANT_ENTRIES` | 5 | 检索返回的片段数 |
| `MODEL_NAME` | `Qwen/Qwen3-8B` | 生成/分类模型 |
| `TEMPERATURE` | 0.5 | 分类任务偏保守 |
| 超时 | `(10, 30)` | 连接 10 秒、读取 30 秒 |
| `HF_HUB_OFFLINE` / `TRANSFORMERS_OFFLINE` | `1` | 强制本地加载，不联网拉权重 |

## 设计要点

**离线优先。** 脚本开头就把两个 HF 环境变量置为 `1`，配合 `%USERPROFILE%\.cache\huggingface\hub\models--BAAI--bge-base-zh-v1.5` 的本地缓存，断网也能跑，避免每次启动都去校验模型。

**向量归一化。** 编码时统一 `normalize_embeddings=True`，这样内积等价于余弦相似度，`util.semantic_search` 直接按分数降序返回。

**切片前不做清洗。** 直接对 `extract_text()` 的原始文本切，保留换行和标点，语义连续性更好；代价是可能出现半句话，检索时靠重叠区补上下文。

**缓存即状态。** `get_chunks_and_emmbeding` 用 `chunks.jsonl` 是否存在来判断要不要重建索引，相当于一个极简的「索引版本号」。

**Prompt 与分类器角色分离。** system 消息固定为「你是一个 RAG 分类器」，用户消息同时带 `text` 和 `context`，换分类体系时只改 system 里的说明和 `PROMPT` 模板。

## 已知限制与排查

- **`torch` 相关的 DLL 报错**：Windows 下多为 VC++ 运行库缺失，装一次 Microsoft Visual C++ Redistributable 即可。
- **首次运行很慢**：要逐页解析 PDF 并对全部片段编码，CPU 上 119 条大约几十秒到一两分钟，属于正常。
- **`chunks.jsonl` 是追加写**（`open(..., "a")`），重复执行建索引会写出重复片段，检索结果出现高度雷同的上下文。重建索引前先删文件。
- **`page.extract_text()` 可能返回 `None`**：扫描版或纯图页会触发 `TypeError`。加一行 `text += page.extract_text() or ""` 即可。
- **按字符硬切**：100 字窗口会切断句子和表格行，知识库如果是结构化文档，建议改成按段落或标题层级切。
- **检索没有重排**：Top-5 直接拼接，没有 Cross-Encoder 重排，问题与片段语义偏差大时容易召回噪声。数据量上来后可以加一层重排模型，或换 Chroma / Qdrant 做持久化向量库。
- **接口失败只记日志**：`get_respon_rag` 非 200 时返回 `None`，主流程会直接打印 `None`，不会重试。要稳一点可以套一层 `tenacity`。
- **JSONL 字段名拼写**：代码里用的是 `emmbeding`（少一个 d），读写都按这个键，改名时两处都要改，否则 KeyError。

## 复用建议

把自己的领域文档（产品手册、FAQ、制度文件）替换 `PDF_PATH`，删掉 `chunks.jsonl` 后重跑；分类体系写进 `SYSTEM_PROMPT` 或 `PROMPT` 模板即可。如果只是做问答而不是分类，把 system 消息改成「根据上下文回答问题，无法回答时明确说明不知道」，输出就会从分类标签变成自然语言答案。