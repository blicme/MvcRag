#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""按固定口径评测当前 RAG 版本，便于版本间对比。

用法：
    python eval/run_eval.py
    python eval/run_eval.py --json eval/last_results.json
    python eval/run_eval.py --no-llm      # 只测检索，不调用模型

指标定义见 eval/metrics-history.md。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import rag  # noqa: E402
from langchain_core.messages import HumanMessage, SystemMessage  # noqa: E402

QUESTIONS_PATH = Path(__file__).resolve().parent / "questions.json"
QUERY_TYPE_LABELS = {"exact": "精确匹配型", "semantic": "语义型", "hybrid": "混合型"}
SPLIT_RE = re.compile(r"[\s，。；：、！？（）()【】\[\]“”\"'·/]+")
CITE_RE = re.compile(r"\[来源:\s*([^\]]+?)\s*\]")
NORM_RE = re.compile(r"[\s，。；：、！？（）()【】\[\]“”\"'·—\-/]+")


def _norm(text: str) -> str:
    return NORM_RE.sub("", text.lower())


def key_point_coverage(answer: str, key_points: list[str]) -> float:
    """粗略的关键点覆盖率：字符串/二字片段匹配，仅用于横向比较。"""
    normalized = _norm(answer)
    scores: list[float] = []
    for point in key_points:
        parts = [p for p in SPLIT_RE.split(point) if p]
        terms: list[str] = []
        for part in parts:
            if re.search(r"[一-鿿]", part) and len(part) > 4:
                terms.extend(part[i : i + 2] for i in range(0, len(part) - 1, 2))
            else:
                terms.append(part)
        terms = [t for t in terms if len(t) >= 2] or [point]
        scores.append(sum(1 for t in terms if _norm(t) in normalized) / len(terms))
    return sum(scores) / len(scores) if scores else 0.0


def evaluate(
    questions_path: Path,
    use_llm: bool = True,
    retrieval_mode: str | None = None,
    use_parent: bool | None = None,
    query_rewrite: bool | None = None,
    use_rerank: bool | None = None,
    evidence_gate: bool | None = None,
) -> list[dict]:
    questions = json.loads(questions_path.read_text(encoding="utf-8"))["questions"]
    store = rag.get_index()
    llm = rag.make_llm() if use_llm else None
    do_rewrite = rag.QUERY_REWRITE_ENABLED if query_rewrite is None else query_rewrite
    do_rerank = rag.RERANK_ENABLED if use_rerank is None else use_rerank
    do_gate = rag.EVIDENCE_GATE_ENABLED if evidence_gate is None else evidence_gate
    results: list[dict] = []

    for item in questions:
        started = time.time()
        rewritten = (
            rag.rewrite_query(item["question"], llm)
            if use_llm and do_rewrite
            else item["question"]
        )
        queries = [item["question"]]
        if rewritten != item["question"]:
            queries.append(rewritten)

        result = rag.retrieve(
            store,
            queries,
            rag.DEFAULT_TOP_K,
            None,
            mode=retrieval_mode,
            use_parent=use_parent,
            use_rerank=do_rerank,
            rerank_query=item["question"],
        )
        hits = result.hits
        sections = [hit.doc.metadata["section"] for hit in hits]
        best = result.vector_best if result.mode != "bm25" else result.bm25_best
        gate_sufficient = None

        if not use_llm:
            final = "[仅检索]"
        elif not rag.has_evidence(result, rag.DEFAULT_THRESHOLD):
            final = rag.REFUSAL
        else:
            if do_gate:
                gate_sufficient = rag.evidence_sufficient(item["question"], hits, llm)
            if gate_sufficient is False:
                final = rag.REFUSAL
            else:
                try:
                    response = llm.invoke(
                        [
                            SystemMessage(content=rag.SYSTEM_PROMPT),
                            HumanMessage(
                                content=rag.build_user_prompt(item["question"], hits)
                            ),
                        ]
                    )
                    final = rag.postprocess(rag._extract_text(response), hits)
                except Exception as exc:  # noqa: BLE001 - 单题失败不应中断整轮评测
                    final = f"[调用失败] {exc}"

        failed = final.startswith("[调用失败]")
        refused = final.strip() == rag.REFUSAL
        cited = CITE_RE.findall(final)
        allowed = {
            f"{hit.context_doc.metadata['source']} 第{hit.context_doc.metadata['section']}节"
            for hit in hits
        }
        citation_ok = (
            bool(cited) and all(c.strip() in allowed for c in cited)
            if use_llm and not refused and not failed
            else None
        )

        if item["type"] == "answerable":
            recall = any(e in sections for e in item.get("expected_chunk_ids", []))
            coverage = (
                key_point_coverage(final, item.get("key_points", []))
                if use_llm and not refused and not failed
                else None
            )
            if failed:
                status = "失败"
            elif not use_llm:
                status = "仅检索"
            else:
                status = "作答" if not refused else "误拒"
        else:
            recall = None
            coverage = None
            if failed:
                status = "失败"
            elif not use_llm:
                status = "仅检索"
            else:
                status = "拒答" if refused else "未拒答"

        results.append(
            {
                "id": item["id"],
                "type": item["type"],
                "query_type": item.get("query_type", ""),
                "query_type_label": QUERY_TYPE_LABELS.get(item.get("query_type", ""), ""),
                "status": status,
                "question": item["question"],
                "search_query": rewritten,
                "search_queries": queries,
                "gate_sufficient": gate_sufficient,
                "rerank_used": result.rerank_used,
                "recall": recall,
                "citation_ok": citation_ok,
                "coverage": coverage,
                "best_score": best,
                "retrieval_mode": result.mode,
                "parent_child": result.parent_child,
                "vector_best": result.vector_best,
                "bm25_best": result.bm25_best,
                "sections": sections,
                "elapsed": time.time() - started,
                "answer": final,
            }
        )
    return results


def _rate(hit: int, total: int) -> str:
    return f"{hit}/{total} ({hit / total:.1%})" if total else "-"


def _avg(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _answerable_line(label: str, rows: list[dict], use_llm: bool) -> str:
    n = len(rows)
    parts = [label, f"n={n}", f"recall={_rate(sum(1 for r in rows if r['recall']), n)}"]
    if use_llm:
        answered = [r for r in rows if r["status"] == "作答"]
        citation_n = sum(1 for r in answered if r["citation_ok"])
        coverages = [r["coverage"] for r in answered if r["coverage"] is not None]
        avg_cov = _avg(coverages)
        parts.append(f"作答={_rate(len(answered), n)}")
        parts.append(f"引用={_rate(citation_n, len(answered))}")
        parts.append(f"覆盖={avg_cov:.0%}" if avg_cov is not None else "覆盖=-")
    avg_latency = _avg([r["elapsed"] for r in rows])
    parts.append(f"延迟={avg_latency:.1f}s" if avg_latency is not None else "延迟=-")
    return "  " + " | ".join(parts)


def _unanswerable_line(label: str, rows: list[dict], use_llm: bool) -> str:
    n = len(rows)
    parts = [label, f"n={n}"]
    if use_llm:
        refused_n = sum(1 for r in rows if r["status"] == "拒答")
        parts.append(f"拒答={_rate(refused_n, n)}")
    avg_latency = _avg([r["elapsed"] for r in rows])
    parts.append(f"延迟={avg_latency:.1f}s" if avg_latency is not None else "延迟=-")
    return "  " + " | ".join(parts)


def summarize(results: list[dict], use_llm: bool) -> None:
    answerable = [r for r in results if r["type"] == "answerable"]
    unanswerable = [r for r in results if r["type"] == "unanswerable"]
    recall_n = sum(1 for r in answerable if r["recall"])
    answered = [r for r in answerable if r["status"] == "作答"]
    citation_n = sum(1 for r in answered if r["citation_ok"])
    refused_n = sum(1 for r in unanswerable if r["status"] == "拒答")
    coverages = [r["coverage"] for r in answered if r["coverage"] is not None]
    total = sum(r["elapsed"] for r in results)

    print("=" * 72)
    print("按题型分类统计（可回答题）:")
    for qtype in ("exact", "semantic", "hybrid"):
        rows = [r for r in answerable if r["query_type"] == qtype]
        if rows:
            print(_answerable_line(QUERY_TYPE_LABELS[qtype], rows, use_llm))
    if answerable:
        print(_answerable_line("合计", answerable, use_llm))

    print("按题型分类统计（拒答题）:")
    if not use_llm:
        print("  （仅检索模式：只统计数量与延迟）")
    for qtype in ("exact", "semantic", "hybrid"):
        rows = [r for r in unanswerable if r["query_type"] == qtype]
        if rows:
            print(_unanswerable_line(QUERY_TYPE_LABELS[qtype], rows, use_llm))
    if unanswerable:
        print(_unanswerable_line("合计", unanswerable, use_llm))

    print("-" * 72)
    print(
        f"可回答题 Recall@{rag.DEFAULT_TOP_K}: {recall_n}/{len(answerable)} "
        f"= {recall_n / len(answerable):.1%}"
    )
    if use_llm:
        print(
            f"可回答题作答率      : {len(answered)}/{len(answerable)} "
            f"= {len(answered) / len(answerable):.1%}  "
            f"(误拒 {len(answerable) - len(answered)})"
        )
        print(f"引用格式/来源合规   : {citation_n}/{len(answered)}")
        print(
            f"不可回答题拒答率    : {refused_n}/{len(unanswerable)} "
            f"= {refused_n / len(unanswerable):.1%}"
        )
        if coverages:
            print(f"关键点覆盖(粗估)    : {sum(coverages) / len(coverages):.1%}")
    print(f"平均单题延迟        : {total / len(results):.1f}s")
    print(f"总耗时              : {total:.1f}s")

    rewritten = sum(1 for r in results if r.get("search_query") != r.get("question"))
    gate_refusals = sum(1 for r in results if r.get("gate_sufficient") is False)
    reranked = sum(1 for r in results if r.get("rerank_used"))
    if use_llm:
        print(f"查询改写生效        : {rewritten}/{len(results)}")
        print(f"证据门拒答          : {gate_refusals} 题")
    print(f"精排生效            : {reranked}/{len(results)}")

    missed = [r["id"] for r in answerable if not r["recall"]]
    false_refusals = [r["id"] for r in answerable if r["status"] == "误拒"]
    if missed:
        print(f"未召回题            : {', '.join(missed)}")
    if false_refusals:
        print(f"误拒题              : {', '.join(false_refusals)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="按固定口径评测 RAG 系统")
    parser.add_argument("--json", type=Path, help="逐题明细保存路径")
    parser.add_argument(
        "--questions",
        type=Path,
        default=QUESTIONS_PATH,
        help="评测集 JSON 路径（默认 eval/questions.json）",
    )
    parser.add_argument("--no-llm", action="store_true", help="只测检索，不调用模型")
    parser.add_argument(
        "--retrieval",
        choices=("hybrid", "vector", "bm25"),
        default=rag.RETRIEVAL_MODE,
        help="检索模式：hybrid=向量+BM25+RRF（默认），vector=仅向量，bm25=仅关键词",
    )
    parser.add_argument(
        "--parent-child",
        action=argparse.BooleanOptionalAction,
        default=rag.PARENT_CHILD_ENABLED,
        help="命中子块后返回整节父块（默认开启；用 --no-parent-child 关闭）",
    )
    parser.add_argument(
        "--query-rewrite",
        action=argparse.BooleanOptionalAction,
        default=rag.QUERY_REWRITE_ENABLED,
        help="用 LLM 改写查询，并和原问题一起检索（默认开启）",
    )
    parser.add_argument(
        "--rerank",
        action=argparse.BooleanOptionalAction,
        default=rag.RERANK_ENABLED,
        help="用 Cross-Encoder 精排（默认开启）",
    )
    parser.add_argument(
        "--evidence-gate",
        action=argparse.BooleanOptionalAction,
        default=rag.EVIDENCE_GATE_ENABLED,
        help="生成前判断证据是否充分，不足则拒答（默认开启）",
    )
    args = parser.parse_args()

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    print(f"模型: {rag.CHAT_MODEL} | embedding: {rag.EMBEDDING_MODEL}")
    print(f"评测集: {args.questions} | 检索模式: {args.retrieval} | "
          f"父块: {'开' if args.parent_child else '关'}")
    print(
        f"切块: {rag.CHUNK_SIZE}/{rag.CHUNK_OVERLAP} | "
        f"top_k: {rag.DEFAULT_TOP_K} | 阈值: {rag.DEFAULT_THRESHOLD}"
    )

    use_llm = not args.no_llm
    print(f"查询改写: {'开' if args.query_rewrite else '关'} | "
          f"精排: {'开' if args.rerank else '关'} | "
          f"精排权重: {rag.RERANK_BLEND} | "
          f"证据门: {'开' if args.evidence_gate else '关'}")
    if not use_llm:
        print("（仅检索模式：不做查询改写和证据门；精排仍可运行）")
    results = evaluate(
        args.questions,
        use_llm=use_llm,
        retrieval_mode=args.retrieval,
        use_parent=args.parent_child,
        query_rewrite=args.query_rewrite,
        use_rerank=args.rerank,
        evidence_gate=args.evidence_gate,
    )

    for r in results:
        recall = "-" if r["recall"] is None else ("命中" if r["recall"] else "未命中")
        coverage = "-" if r["coverage"] is None else f"{r['coverage']:.0%}"
        citation = "-" if r["citation_ok"] is None else ("合规" if r["citation_ok"] else "不合规")
        print(
            f"{r['id']:4} {r['status']:4} "
            f"证据={'-' if r['gate_sufficient'] is None else ('足' if r['gate_sufficient'] else '不足'):2} "
            f"召回={recall:4} 引用={citation:4} "
            f"覆盖={coverage:4} best={r['best_score']:.3f} {r['elapsed']:5.1f}s"
        )
        print(f"  {r['answer'].replace(chr(10), ' ')[:300]}")

    summarize(results, use_llm=use_llm)

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(results, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"明细已保存: {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())