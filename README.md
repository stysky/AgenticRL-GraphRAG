# GraphSR-RL｜预算约束的图检索 Agent 与搜索策略强化学习

**GraphSR** 取自 **Graph Search–Read**。系统让两个模块分工处理多跳问答。Qwen 决定还缺什么、要查什么、何时停。作答链读取本回合累计交付的原文，给出答案和可追溯引用，或在判断证据不足时拒答。默认 Qwen 搜索策略加载第 165 批 GRPO 的 LoRA 检查点。本仓库发布这套推理运行时和 CPU Demo。

## 跑通 CPU Demo

在终端用 Python 3.12 跑下面的命令。

```bash
git clone https://github.com/stysky/budgeted-agentic-graphrag.git
cd budgeted-agentic-graphrag
python -m pip install . -c requirements-demo.txt
python -m budgeted_graphrag demo --out artifacts/demo
```

Demo 问的是虚构电影《Glass Signal》的导演出生在哪儿。首轮找到导演是 Mira Vale，补查找到出生地 **Lake Rowan**。终端会显示 `searches: 1`，并返回两条引用 `E001`、`E002`，分别证明导演身份及其出生地。

Demo 在 CPU 上运行，用脚本模拟模型输出，实际执行图检索、预算控制和原文引用核验。输出目录会保存 `result.json`（最终结果）、`episode.json`（终局状态）、`events.jsonl`（搜索、送达与交接事件）及 `generations.jsonl`（生成回执）。重跑时换一个新目录。

## 当前默认流程

```mermaid
flowchart TD
    Q["输入多跳问题"] --> R["BM25 + PPR 融合检索<br/>首轮 Top-6"]
    R --> E["汇集本回合原文<br/>保留稳定引用 ID"]
    E --> B{"预算还允许补查？"}
    B -->|"允许"| S{"Qwen 搜索策略<br/>判断缺口，严格解析末行动作"}
    S -->|"SEARCH：查缺失关系"| G["同一检索器补查<br/>每次 Top-3，排除已送达原文"]
    G --> E
    S -->|"STOP"| H["按证据包交接<br/>作答范围限于已交付原文"]
    B -->|"只剩终局，直接交接"| H
    H --> A["作答链<br/>适用时本地比较，其余交给 DeepSeek Reader"]
    A --> V["核验答案、引用 ID 与原文引句"]
    V -->|"核验通过"| F["返回答案和引用，或证据不足拒答"]
    V -->|"核验失败"| X["记录提交失败"]
```

- **检索**复用 `clean-graphrag V3.6.2`。BM25 按词项找原文，个性化 PageRank（PPR）沿图找相关段落，两路按排名融合。首轮与补查共用同一索引。
- **搜索策略**使用 Qwen3.5-4B Non-Thinking。末行动作是 `SEARCH: <query>` 或 `STOP`。还有第二次补查机会时，Qwen 会看到上一次查询和该次补查实际送达的正文编号，便于查找仍缺失的关系。
- **终局**由证据范围受限的作答链处理。首轮正文和补查正文共用一份证据记录，引用必须指向已交付段落，引句必须能在原文中找到。

| 预算 | 默认值 |
| --- | --- |
| 补查 | 首轮自动 Top-6，最多两次 Top-3 补查 |
| 原文 | 最多 12 段、4,096 证据 Token |
| Qwen 生成 | 16,384 Token 上下文、单次最多生成 1,024 Token、单题累计最多 3,072 Token |

## 这版实际验证过什么

| 验证项 | 实际结果 |
| --- | --- |
| 公开版 CPU Demo | 一次补查后返回 `Lake Rowan`，两条原文引用均通过核验 |
| 发布包回归 | 3 项通过，覆盖严格动作解析、补查后引用核验以及预算耗尽后直接交接 |
| 检索一致性 | 15 条查询与原 BM25 + PPR 检索桥逐条对照，排名一致 |
| Reader 一致性 | 回放 6 条已归档的草稿，Reader 请求、最终提交和引用一致 |

**真实模型诊断。** 在事先冻结的 6 道 2Wiki 历史缺证难题上，复用原格式版的真实回执，与启用第二次补查引导后的真实 Qwen 和 DeepSeek 运行配对。

| 指标 | 原格式版 | 当前默认 |
| --- | ---: | ---: |
| 原样重复查询 | 1 次 | 0 次 |
| 至少召回一篇缺失的标注支持文档 | 2/6 | 4/6 |
| 找齐并交付标注支持文档 | 0/6 | 1/6 |
| 答案精确匹配（EM） | 1/6 | 1/6 |
| 精确答对且引齐标注支持文档 | 0/6 | 0/6 |

实际触发新引导的 4 道均未找齐标注支持文档，新增的一次完整找回发生在未触发新引导的题上。唯一一次精确匹配伴随事实绑定错误。这组六题用于诊断补查行为，结果只适用于该样本。

```bash
python -m budgeted_graphrag config
python -m unittest discover -s tests -v
```

## 使用真实模型

真实推理使用 Linux CUDA、vLLM 0.25.1 和 BF16。准备好锁定 revision 的 Qwen3.5-4B、包含 `checkpoint.json`、`adapter_config.json` 和 `adapter_model.safetensors` 的第 165 批检查点目录，以及旧版 V3.6.2 图索引。公开仓库提供源码和合成语料，真实部署需要从有权限的存储另行取得模型、Adapter 和索引。

在进程环境设置 `DEEPSEEK_API_KEY` 后执行。需要调用 `deepseek-flash` 时，请求会发送问题和当前授权证据，可能产生费用。

```bash
python -m pip install '.[live]'
python -m budgeted_graphrag run "你的问题" --model /path/to/qwen3.5-4b --adapter /path/to/batch-165/checkpoint --index /path/to/legacy/index --out artifacts/live-1
```

[冻结版本 default-v1](https://github.com/stysky/budgeted-agentic-graphrag/tree/default-v1) · [运行配置及索引散列](src/budgeted_graphrag/release-lock.json) · [模型文件及版本](src/budgeted_graphrag/model-lock.json) · [代码来源](PROVENANCE.json)
