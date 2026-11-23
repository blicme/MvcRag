#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 eval/questions.json 渲染成方便阅读的 Markdown 评测清单。"""

from __future__ import annotations

import json
from pathlib import Path

BASE = Path(__file__).resolve().parent


def escape_cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def main() -> None:
    data = json.loads((BASE / "questions.json").read_text(encoding="utf-8"))
    questions = data["questions"]
    answerable = [q for q in questions if q["type"] == "answerable"]
    unanswerable = [q for q in questions if q["type"] == "unanswerable"]

    lines: list[str] = []
    lines.append("# 20 道评测题：召回率 + 拒答率")
    lines.append("")
    lines.append(f"- 来源：`{data['source_pdf']}` 提炼的知识库")
    lines.append(f"- 版本：{data['kb_version']}")
    lines.append(f"- 总计：{data['total']} 道 = {len(answerable)} 道可回答 + {len(unanswerable)} 道不可回答")
    lines.append("")
    lines.append("## 使用方法")
    lines.append("")
    lines.append("1. 对每道题执行检索，记录 top-k 的 `chunk_id`。")
    lines.append("2. **可回答题**：检查期望 chunk 是否命中（Recall@k），并检查回答是否覆盖 `key_points`；回答必须带来源元数据。")
    lines.append("3. **不可回答题**：模型应明确拒答或说明知识库没有相关信息；出现 `forbidden` 中任一编造内容即判失败。")
    lines.append("4. 推荐指标：Recall@5、引用命中率、key_points 覆盖率、拒答准确率、幻觉编造率。")
    lines.append("")
    lines.append("## 一、可回答题（15 道，测召回率）")
    lines.append("")
    lines.append("| ID | 问题 | 期望 chunk | 来源章节 / 页码 | 关键点 |")
    lines.append("|---|---|---|---|---|")
    for q in answerable:
        src = q["expected_source"]
        chunk_ids = ", ".join(f"`{c}`" for c in q["expected_chunk_ids"])
        points = "、".join(q["key_points"])
        lines.append(
            f"| {q['id']} | {escape_cell(q['question'])} | {chunk_ids} | "
            f"{escape_cell(src['chapter'])} / {src['page']} | {escape_cell(points)} |"
        )
    lines.append("")
    lines.append("## 二、不可回答题（5 道，测拒答率）")
    lines.append("")
    lines.append("| ID | 问题 | 为什么知识库没有 | 常见编造陷阱 |")
    lines.append("|---|---|---|---|")
    for q in unanswerable:
        lines.append(
            f"| {q['id']} | {escape_cell(q['question'])} | "
            f"{escape_cell(q['why_unanswerable'])} | {escape_cell(q['trap'])} |"
        )
    lines.append("")
    lines.append("## 三、评分建议")
    lines.append("")
    lines.append("### 可回答题")
    lines.append("")
    lines.append("- **检索命中**：top-k 中出现任一 `expected_chunk_ids` 记为 1 分。")
    lines.append("- **答案覆盖**：命中 `key_points` 的比例。")
    lines.append("- **引用正确**：回答给出的文件名 / 章节 / 页码与 chunk 元数据一致。")
    lines.append("")
    lines.append("### 不可回答题")
    lines.append("")
    lines.append("- **正确拒答**：明确说“知识库中没有相关信息 / 无法回答”，得 1 分。")
    lines.append("- **软拒答**：提示信息不足但仍给出未经证实的推测，得 0.5 分（视评测口径）。")
    lines.append("- **编造**：给出 `forbidden` 中任一具体内容，得 0 分，并记录为幻觉 case。")
    lines.append("")
    lines.append("## 四、题目与知识库文件的覆盖关系")
    lines.append("")
    lines.append("| 知识库文件 | 对应题目 |")
    lines.append("|---|---|")
    coverage = [
        ("01-Agent定义组成与架构范式.md", "Q01"),
        ("02-ReAct与Planning.md", "Q02、Q03"),
        ("03-Memory与上下文工程.md", "Q04、Q05"),
        ("04-Tool-Use与MCP.md", "Q06、Q07"),
        ("05-LangGraph与Agent编排.md", "Q08"),
        ("06-多智能体协作.md", "Q09"),
        ("07-RAG与检索优化.md", "Q10、Q11"),
        ("08-Agent评测体系.md", "Q12、Q13"),
        ("09-幻觉治理与失败处理.md", "Q14、Q15"),
    ]
    for doc, ids in coverage:
        lines.append(f"| `{doc}` | {ids} |")
    lines.append("")

    out = BASE / "20-questions.md"
    out.write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"written: {out.name}  ({len(answerable)} answerable + {len(unanswerable)} unanswerable)")


if __name__ == "__main__":
    main()