# MvcRag：中文 Agent 知识库 RAG

从最小闭环逐步迭代出来的中文 RAG 实验项目：向量检索 → BM25 混合召回 → RRF 融合 → 父子索引 → Cross-Encoder 精排 → 证据门 → 可溯源回答。

项目重点不是“堆技术名词”，而是**每一步都有可复现的评测指标、失败记录和回退机制**。适合作为 RAG / Agent 应用开发的学习项目与求职作品。

- 知识库：`agent-kb/` 下 9 个 Markdown 文件、111 个正文章节
- 评测集：`eval/questions.json`，92 题（77 道可回答 + 15 道应拒答）
- 当前版本：v4
- 指标记录：[`eval/metrics-history.md`](eval/metrics-history.md)
- 问题记录：[`docs/issues.md`](docs/issues.md)

---

## 一、整体架构

```mermaid
flowchart TD
    Q[用户问题] --> RW[查询改写]
    Q --> OQ[原问题]
    RW --> QS[检索查询集合]
    OQ --> QS
    QS --> V[FAISS 向量检索]
    QS --> B[jieba + BM25]
    V --> RRF[加权 RRF 融合]
    B --> RRF
    RRF --> RR[Cross-Encoder 精排]
    RR --> DD[按章节去重]
    DD --> PC[父子索引：回取整节父块]
    PC --> G{证据门：证据是否充分?}
    G -->|充分| LLM[DeepSeek 生成回答]
    G -->|不足| REF[[无相关证据]]
    LLM --> CITE[回答末尾标注来源]
```

核心链路：

1. **查询理解**：LLM 把口语化问题改写成检索 query；原问题和改写 query 一起检索，避免改写丢词。
2. **混合召回**：FAISS 向量召回 + jieba BM25 关键词召回。
3. **加权 RRF**：按排名融合两路结果，BM25 权重 1.5。
4. **Cross-Encoder 精排**：`BAAI/bge-reranker-base` 重新打分，再与 RRF 分数按 0.25 / 0.75 混合，兼顾精度和稳定召回。
5. **父子索引**：子 chunk 检索命中后，返回整节父块，解决“只给模型看一块、证据不完整”的问题。
6. **证据门**：生成前判断证据是否足够回答核心问题；不足直接输出 `[无相关证据]`，不靠提示词“自觉拒答”。
7. **可溯源回答**：回答末尾标注 `[来源: 文件名 第章节ID节]`。

---

## 二、核心特性

- **中文优先**：`BAAI/bge-small-zh-v1.5`（512 维，查询侧带 BGE 检索指令）+ jieba 中文分词。
- **混合检索**：向量语义召回 + BM25 精确词命中，加权 RRF 融合。
- **父子索引**：小 chunk 负责检索，整节父块负责生成，兼顾精度与上下文完整性。
- **精排**：Cross-Encoder 只对候选重新打分；精排分数与 RRF 混合，避免单题误排导致召回下降。
- **证据门**：Self-RAG 风格的生成前检查，把“拒答”从提示词约束变成独立护栏。
- **可评测**：92 题测试集，按精确匹配型 / 语义型 / 混合型分类统计召回、作答、引用、拒答和覆盖率。
- **可回退**：每个稳定版本都有 Git 提交；问题记录里区分“已解决 / 已回退 / 待解决”。

---

## 三、评测结果

测试集：`eval/questions.json`（v2-92）
- 77 道可回答题
- 15 道应拒答题
- 按查询类型标注：精确匹配型 29 / 语义型 35 / 混合型 28

### 版本演进

| 版本 | 主要变化 | Recall@4 | 作答率 | 引用合规 | 拒答率 | 覆盖率 | 平均延迟 |
|---|---|---:|---:|---:|---:|---:|---:|
| v0 | 纯向量检索 | 79.2% | 64.9% | 100% | 100% | 61.2% | 4.6s |
| v1 | + BM25 + RRF | 100% | 88.3% | 100% | 93.3% | 66.5% | 4.1s |
| v2 | + 父子索引 | 100% | 100% | 100% | 86.7% | 79.2% | 3.9s |
| **v4** | **+ bge + 双路改写 + 精排 + 证据门** | **100%** | **100%** | **100%** | **100%** | **80.0%** | **17.0s** |

> v3 尝试过查询改写 + 查询路由 + 编号引用，因召回和作答回归已整体回退，指标保留在 `eval/metrics-history.md` 作为尝试记录。

### v4 按题型结果

| 题型 | 数量 | Recall@4 | 作答率 | 引用合规 | 关键点覆盖 | 平均延迟 |
|---|---:|---:|---:|---:|---:|---:|
| 精确匹配型 | 23 | 100% | 100% | 100% | 84% | 16.4s |
| 语义型 | 30 | 100% | 100% | 100% | 78% | 18.8s |
| 混合型 | 24 | 100% | 100% | 100% | 78% | 18.5s |
| **合计** | **77** | **100%** | **100%** | **100%** | **80.0%** | **18.0s** |

**注意**：这些数字是在由知识库生成的 92 题测试集上得到的，关键词重合度较高；100% 不代表真实场景同样水平。指标口径、逐题备注和失败分析见 [`eval/metrics-history.md`](eval/metrics-history.md)。

---

## 四、快速开始

### 1. 安装依赖

```bash
python -m pip install -r requirements.txt
```

### 2. 配置 API Key

Windows：

```bash
copy .env.example .env
```

Git Bash / Linux / macOS：

```bash
cp .env.example .env
```

编辑 `.env`，填入 DashScope 的 Anthropic 兼容端点 Key：

```ini
ANTHROPIC_BASE_URL=https://dashscope.aliyuncs.com/apps/anthropic
ANTHROPIC_API_KEY=你的Key
RAG_CHAT_MODEL=deepseek-v4.1-flash-1017
```

`.env` 已被 `.gitignore` 忽略，不会提交。

### 3. 首次下载本地模型

项目会用到：

- `BAAI/bge-small-zh-v1.5`（中文 embedding，约 90MB）
- `BAAI/bge-reranker-base`（Cross-Encoder 精排，约 1.1GB）

如果直连 HuggingFace 较慢，可以先设置镜像（首次运行）：

```bash
# Git Bash
export HF_ENDPOINT=https://hf-mirror.com

# Windows CMD
set HF_ENDPOINT=https://hf-mirror.com
```

### 4. 构建索引

```bash
python rag.py build
```

预期输出：111 个父块 / 207 个子 chunk。

### 5. 提问

```bash
python rag.py ask "Agent 在学术上由哪几个核心模块组成？"
```

查看检索明细：

```bash
python rag.py ask "Agent 用状态机编排时，状态机卡死怎么排查？" --debug
```

### 6. 运行评测

```bash
python eval/run_eval.py
```

完整 v4 评测约 25～30 分钟（每题 3 次模型调用 + 本地精排）。

只测检索、不调用模型：

```bash
python eval/run_eval.py --no-llm
```

### 7. 关闭单项能力对比

```bash
python rag.py ask "问题" --no-query-rewrite   # 关闭查询改写
python rag.py ask "问题" --no-rerank          # 关闭精排
python rag.py ask "问题" --no-evidence-gate   # 关闭证据门
python rag.py ask "问题" --no-parent-child    # 关闭父子索引
```

评测脚本支持同名参数，例如：

```bash
python eval/run_eval.py --no-rerank --no-evidence-gate
```

---

## 五、目录结构

```text
.
├── agent-kb/                    # 知识库：9 个 Markdown 主题文件
├── eval/
│   ├── questions.json           # v2-92 测试集
│   ├── questions-legacy-20.json # 原始 20 题，用于和 v0 对比
│   ├── run_eval.py              # 固定口径评测脚本
│   └── metrics-history.md       # 每版指标、配置、失败记录
├── docs/
│   └── issues.md                # 问题记录：现象、原因、解决方法、验证
├── rag.py                       # 主脚本：加载、索引、检索、改写、精排、证据门、生成
├── requirements.txt
├── .env.example
└── index/                       # 生成的 FAISS 索引与父块，已忽略
```

---

## 六、技术选型说明

| 能力 | 选型 | 原因 |
|---|---|---|
| Embedding | `BAAI/bge-small-zh-v1.5` | 中文效果好、512 维、体积小，CPU 可跑 |
| 关键词检索 | jieba + `rank-bm25` | 纯 Python，Windows 友好，不需要 Elasticsearch |
| 向量库 | FAISS | 本地、轻量、无需额外服务 |
| 融合 | 加权 RRF | 只看排名，不直接比较向量分和 BM25 分 |
| 精排 | `BAAI/bge-reranker-base` | 中文 Cross-Encoder，效果和体积平衡 |
| 大模型 | DashScope Anthropic 兼容端点 | 与 Claude Code 当前使用的 API 相同 |

---

## 七、已知限制

- **延迟较高**：v4 平均约 17 秒/题，主要来自查询改写、证据门、生成和精排。可通过 `--no-query-rewrite` / `--no-evidence-gate` / `--no-rerank` 降级。
- **覆盖率约 80%**：多部分问题仍可能只回答一部分；不是 100% 完整。
- **测试集偏乐观**：92 题由同一知识库生成，关键词重合度高；真实业务需要重新构建测试集。
- **证据门是模型判断**：偶尔会误拒或误放行；当前已通过规则校准 Q78，但仍需持续评测。
- **不是生产系统**：没有鉴权、限流、监控、人工确认和灰度发布，只适合作为学习/求职项目。

---

## 八、问题记录

开发过程中遇到的问题、原因、解决方法和验证都记录在 [`docs/issues.md`](docs/issues.md)，包括：

- 模型名带 `[1M]` 导致 API 400
- DashScope embedding 接口不可用 → 本地 bge
- 代码块里的 `#` 被误当章节标题
- 附录章节污染检索
- 每节只送一块导致误拒 → 父子索引
- 纯精排把 RRF 命中挤出前 4 → 0.25/0.75 混合
- 证据门对多部分问题过严 → 核心答案判断规则
- v3 的查询改写/路由/编号引用为什么回退

---

## 九、License

本项目仅用于学习与技术交流，未附带开源许可证；如需商用或二次分发，请先与作者确认。