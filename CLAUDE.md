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
python eval/run_eval.py             # 按固定口径评测当前版本
python eval/run_eval.py --no-llm    # 只测检索，不调用模型
python eval/run_eval.py --questions eval/questions-legacy-20.json  # 用原始 20 题
```

## 版本指标

- 每次改版后，用 `python eval/run_eval.py` 重跑，并把结果追加到 `eval/metrics-history.md`。
- 主测试集 `eval/questions.json` 为 v2-92（77 道可回答 + 15 道拒答，按 精确匹配型/语义型/混合型 标注；JSON 键为 exact/semantic/hybrid）。
- 原始 20 题保留在 `eval/questions-legacy-20.json`，用于和 v0 对比。
- 评测输出会按 精确匹配型 / 语义型 / 混合型 分类统计召回、作答、引用、拒答和延迟。
- 对比版本时，同时记录配置变化；不同测试集的分数不能直接比较。