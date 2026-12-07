# SFT 数据增广与清洗（program_clean_data.py）

把一份原始指令微调样本逐条送进大模型，让模型按原样本「同义改写 / 换角度 / 换风格」生成 3 条新样本，边生成边做格式清洗、长度过滤和 MD5 去重，最后以追加方式写入 CSV，并用指纹记录断点，中断后重跑不会重复烧 token。

## 流程

```
raw_samples1.csv
   │  pandas 读取 → itertuples 逐行
   ▼
拼接 instruction + input + output → 归一化 → MD5 指纹
   │
   ├─ 指纹已在 processed.json 里 → 跳过（断点续跑）
   ▼
调用 SiliconFlow /chat/completions（Qwen2.5-7B-Instruct）
   │  失败按 5 次 / 间隔 5 秒重试
   ▼
剥离 ```json 代码块 → json.loads
   ▼
逐条质检：字段非空、output 长度 > 8、output MD5 去重
   ▼
非空 → 追加写入 aug_samples1.csv，指纹落盘
空   → 只落盘指纹，不写数据
```

## 输入

`raw_samples1.csv`，UTF-8 编码，三列：

| 列名 | 含义 | 说明 |
| --- | --- | --- |
| instruction | 任务指令 | 必填，作为增广的种子 |
| input | 输入内容 | 可为空，空值统一转成空字符串 |
| output | 期望输出 | 必填，长度和事实正确性决定增广质量 |

当前样例是「大模型数据增广」「SFT 脏数据判断」这类概念问答，可以换成任何业务领域的样本。

## 输出

- `aug_samples1.csv`：增广结果，列仍为 `instruction / input / output`。首次运行写表头，之后以 `mode="a"` 追加，中途断线不会作废前面已生成的部分。
- `processed.json`：已完成原始行的指纹列表（`instruction|||input|||output` 归一化后取 MD5），是断点续跑的依据。
- `run.log`：运行日志，含每行处理、重试次数、异常堆栈。
- `result.jsonl`：可选的 JSONL 输出，`dict_to_jsonl` 已写好但主流程里被注释，需要 JSONL 格式时取消注释即可（注意它和 CSV 会同时产出）。

## 关键参数

| 变量 | 当前值 | 作用 |
| --- | --- | --- |
| `AUG_NUM` | 3 | 每条原始样本生成的新样本数，会格式化进 system prompt |
| `MODEL_NAME` | `Qwen/Qwen2.5-7B-Instruct` | 增广模型 |
| `TEMPERATURE` | 0.7 | 偏发散，保证改写多样性 |
| `TIMEOUT` | 30 秒 | 单次请求超时 |
| `URL` | `https://api.siliconflow.cn/v1/chat/completions` | 接口地址 |
| 重试策略 | 5 次 / 固定 5 秒 | 只对网络异常和 JSON 解析错重试 |

想控制成本，先调小 `AUG_NUM` 或把 `raw_samples1.csv` 截成几十行试跑；想提升多样性，把 `TEMPERATURE` 调到 0.8～0.9，但要注意事实漂移。

## 设计要点

**指纹而不是原文判重。** `get_fingerprint` 依次做 Unicode NFC 归一化、剥离零宽字符（`\u200b-\u200f\u2060`）、全角空格转半角、连续空白压缩、去首尾空白，再算 MD5。这样「同一句话换个全角空格或混入不可见字符」会被识别为同一条，避免重复付费。

**两层去重。** 源行层用 `processed.json` 防重复增广；结果层用 `quality_data` 里的 `seen_fp` 防同一批里模型输出雷同。

**质检门槛低但有底线。** 只拦三类：instruction 和 output 同时为空、output 不是字符串、output 去空白后不超过 8 个字符。长度阈值可按业务调，`quality_data` 里改 `<= 8` 一处即可。

**异常不污染断点。** 单行处理抛异常时只记日志、不写指纹，下次重跑会重新处理这一行，不会造成数据缺口。

**JSON 容错。** 模型常把 JSON 包在 ```json 代码块里，`clean_response_json` 用正则 `DOTALL|MULTILINE|IGNORECASE` 剥掉围栏再解析。

## 已知限制与排查

- **`pandas`、`tenacity` 未装进 `venv`**，直接运行会 `ModuleNotFoundError`。先 `pip install pandas tenacity`。
- **PDF 无关**：本项目只处理 CSV，不需要 `chunks.jsonl`。
- **模型偶尔返回非 JSON**：会在重试 5 次后抛错，该行不写指纹，重跑会再试。如果某个样本稳定触发，说明 prompt 对它太复杂，考虑换模型或简化该行。
- **增广样本的事实性没有校验**：`quality_data` 只看格式、长度、重复，不判断内容是否正确。正式用于训练前建议抽检 10%～20%，或再加一层规则/模型打分。
- **追加写 CSV 的兼容性**：用 Excel 打开过 `aug_samples1.csv` 再保存，可能破坏 UTF-8 编码和列结构。批量跑之前先关掉 Excel。
- **长时间运行建议放后台**：几百行以上会跑很久，用 `Start-Process` 或计划任务跑，日志看 `run.log`。

## 复用建议

把 `raw_samples1.csv` 换成自己的样本、`SYSTEM_PROMPT` 里的格式约束改成目标任务（如「生成客服对话」「生成物流单证问答」），其余逻辑不用动。做多轮增广时记得先删 `processed.json` 再重跑，否则会被判为已处理而全部跳过。