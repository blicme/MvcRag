# 项目说明（给 Claude 看）

## 和用户交流时

- 用户是**编程小白**，请始终使用**简体中文**交流。
- 解释要通俗，少用专业术语；必须用术语时，用一句话顺带解释。
- 给命令时说明在哪里执行、会做什么，不要假设用户熟悉命令行。
- 改代码前先说清楚要改什么、为什么；不确定时先问，不要猜。

## 项目简介

这是一个最小闭环 RAG 示例：读取 `agent-kb/` 下的 Markdown 知识库，用 FAISS 做向量检索，
再调用 DashScope 的 Anthropic 兼容端点（与 Claude Code 当前使用的 API 相同）回答问题。

- 主脚本：`rag.py`
- 当前版本：v4（bge 中文 embedding + 原问题/改写双路检索 + Cross-Encoder 精排 + 证据门；v3 的查询路由/编号引用已回退）
- 问题记录：`docs/issues.md`（发现问题先记录；解决后补方法和验证）
- 默认检索：`hybrid`（FAISS 向量 + jieba BM25，RRF 融合，k=20，BM25 权重 1.5）
- 父子索引：命中子 chunk 后返回整节父块（默认开启，`--no-parent-child` 可关闭）
- 查询改写：LLM 改写 query，并与原问题双路检索（默认开启，`--no-query-rewrite` 关闭）
- 精排：`BAAI/bge-reranker-base`，与 RRF 分数按 0.25/0.75 混合（默认开启，`--no-rerank` 关闭）
- 证据门：生成前判断证据是否充分，不足直接拒答（默认开启，`--no-evidence-gate` 关闭）
- 索引清洗：构建时过滤“本文件覆盖的原始章节”等附录（`RAG_SKIP_APPENDIX=1`）
- 知识库：`agent-kb/*.md`
- 评测集：`eval/questions.json`
- 密钥配置：`.env`（已被 .gitignore 忽略，不要提交）
- 索引产物：`index/`（已被忽略，可随时重建）

## 常用命令

```bash
python rag.py build                 # 重建索引
python rag.py ask "你的问题"         # 提问
python rag.py ask "问题" --debug     # 查看检索分数
python rag.py ask "问题" --section RAG-10   # 按章节过滤
python rag.py ask "问题" --retrieval hybrid --debug   # hybrid / vector / bm25
python rag.py ask "问题" --no-parent-child            # 关闭父子索引，只送命中块
python rag.py ask "问题" --no-query-rewrite           # 关闭查询改写
python rag.py ask "问题" --no-rerank                  # 关闭精排
python rag.py ask "问题" --no-evidence-gate           # 关闭证据门
python eval/run_eval.py             # 按固定口径评测当前版本
python eval/run_eval.py --no-llm    # 只测检索，不调用模型
python eval/run_eval.py --retrieval vector   # 用旧向量检索口径对比
python eval/run_eval.py --no-parent-child    # 关闭父子索引对比
python eval/run_eval.py --no-query-rewrite   # 关闭查询改写对比
python eval/run_eval.py --no-rerank          # 关闭精排对比
python eval/run_eval.py --no-evidence-gate   # 关闭证据门对比
python eval/run_eval.py --questions eval/questions-legacy-20.json  # 用原始 20 题
```

## 版本指标

- 每次改版后，用 `python eval/run_eval.py` 重跑，并把结果追加到 `eval/metrics-history.md`。
- 主测试集 `eval/questions.json` 为 v2-92（77 道可回答 + 15 道拒答，按 精确匹配型/语义型/混合型 标注；JSON 键为 exact/semantic/hybrid）。
- 原始 20 题保留在 `eval/questions-legacy-20.json`，用于和 v0 对比。
- 评测输出会按 精确匹配型 / 语义型 / 混合型 分类统计召回、作答、引用、拒答和延迟。
- 对比版本时，同时记录配置变化；不同测试集的分数不能直接比较。