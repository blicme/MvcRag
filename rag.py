#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""最小闭环 RAG：知识库 → FAISS 检索 → LLM 回答（可溯源、可拒答）。

链路：
    DirectoryLoader 加载 agent-kb/*.md
    → 按 "## 章节" 切分并附加元数据（文件名 / 章节 ID / 标题 / 主题）
    → RecursiveCharacterTextSplitter 切块
    → 本地多语言 Embedding + FAISS 向量检索
    → BM25 关键词检索（jieba 中文分词）
    → RRF（Reciprocal Rank Fusion）融合两路结果
    → ChatAnthropic 调用与 Claude Code 相同的 DashScope Anthropic 兼容端点

用法：
    python rag.py build
    python rag.py ask "Agent 在学术上由哪几个核心模块组成？"
    python rag.py ask "Rerank 后一般返回几个块？" --section RAG-10
    python rag.py ask "RAG 如何优化召回？" --source 07-RAG --debug
    python rag.py ask "..." --filter topics=RAG --filter section=RAG
    python rag.py ask "..." --retrieval hybrid --debug   # hybrid / vector / bm25
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

# langchain-community 已进入维护期，导入时会打印弃用警告，这里只屏蔽这一条，保持输出干净。
warnings.filterwarnings(
    "ignore",
    message=r".*langchain-community.*sunset.*",
    category=DeprecationWarning,
)
warnings.filterwarnings("ignore", message=r".*pkg_resources.*")

from dotenv import load_dotenv
import jieba
from langchain_anthropic import ChatAnthropic
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

jieba.setLogLevel(logging.WARNING)

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _path_from_env(name: str, default: str) -> Path:
    path = Path(os.getenv(name, default))
    return path if path.is_absolute() else BASE_DIR / path


def _env_flag(name: str, default: str = "1") -> bool:
    return os.getenv(name, default).strip().lower() not in ("0", "false", "no", "off")


KB_DIR = _path_from_env("RAG_KB_DIR", "agent-kb")
INDEX_DIR = _path_from_env("RAG_INDEX_DIR", "index/faiss_kb")

CHAT_MODEL = os.getenv("RAG_CHAT_MODEL", "deepseek-v4.1-flash-1017")
BASE_URL = os.getenv("ANTHROPIC_BASE_URL", "https://dashscope.aliyuncs.com/apps/anthropic")
API_KEY = os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN")
EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
_EMBEDDING_INSTRUCTION_ENV = os.getenv("RAG_EMBEDDING_QUERY_INSTRUCTION")
EMBEDDING_QUERY_INSTRUCTION = (
    _EMBEDDING_INSTRUCTION_ENV
    if _EMBEDDING_INSTRUCTION_ENV is not None
    else ("为这个句子生成表示以用于检索相关文章：" if "bge" in EMBEDDING_MODEL.lower() else "")
)

CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", "100"))
DEFAULT_TOP_K = int(os.getenv("RAG_TOP_K", "4"))
DEFAULT_THRESHOLD = float(os.getenv("RAG_SCORE_THRESHOLD", "0.25"))
RETRIEVAL_MODE = os.getenv("RAG_RETRIEVAL", "hybrid").lower()
RRF_K = int(os.getenv("RAG_RRF_K", "20"))
RRF_VECTOR_WEIGHT = float(os.getenv("RAG_RRF_VECTOR_WEIGHT", "1.0"))
RRF_BM25_WEIGHT = float(os.getenv("RAG_RRF_BM25_WEIGHT", "1.5"))
PARENT_CHILD_ENABLED = _env_flag("RAG_PARENT_CHILD")
SKIP_APPENDIX = _env_flag("RAG_SKIP_APPENDIX")
QUERY_REWRITE_ENABLED = _env_flag("RAG_QUERY_REWRITE")
RERANK_ENABLED = _env_flag("RAG_RERANK")
RERANK_MODEL = os.getenv("RAG_RERANK_MODEL", "BAAI/bge-reranker-base")
RERANK_CANDIDATES = int(os.getenv("RAG_RERANK_CANDIDATES", "20"))
RERANK_BLEND = float(os.getenv("RAG_RERANK_BLEND", "0.25"))
EVIDENCE_GATE_ENABLED = _env_flag("RAG_EVIDENCE_GATE")
REFUSAL = "[无相关证据]"

SYSTEM_PROMPT = """你是一个严谨的中文知识库问答助手。
你只能依据用户提供的【检索资料】回答，禁止使用资料之外的知识，禁止猜测、补全或编造。

规则：
1. 如果资料不足以回答问题，或缺少关键信息，只输出：[无相关证据]
2. 用中文回答，先给结论再分点说明，控制在 400 字以内。
3. 不要提及“资料1/片段1”这类编号，直接回答问题。
4. 回答最后必须单独一行标注来源，格式严格为：[来源: 文件名 第章节ID节]
   多个来源用空格分隔，例如：[来源: 07-RAG与检索优化.md 第RAG-02节] [来源: 08-Agent评测体系.md 第EVAL-03节]
5. 只能引用【检索资料】中出现过的文件名和章节 ID，不得编造来源。
"""

FRONTMATTER_RE = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.DOTALL)
SECTION_ID_RE = re.compile(r"^([A-Za-z][A-Za-z0-9]*-\d+)\s*[·:：]\s*(.+)$")
CITE_BLOCK_RE = re.compile(r"\[\s*来源\s*[:：]\s*([^\[\]]*?)\s*\]")
CITE_PARSE_RE = re.compile(r"([^\s`]+\.md)\s*第\s*(.+?)\s*节")
REFUSAL_PHRASES = ("无法回答", "没有相关信息", "资料不足", "信息不足", "无法提供")


# ---------------------------------------------------------------------------
# 加载与切块
# ---------------------------------------------------------------------------

def _parse_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """解析 Markdown 文件头部的 YAML frontmatter。"""
    match = FRONTMATTER_RE.match(text)
    if not match:
        return {}, text
    raw, body = match.group(1), text[match.end():]
    try:
        import yaml

        meta = yaml.safe_load(raw) or {}
        return meta if isinstance(meta, dict) else {}, body
    except Exception:
        return {}, body


def _is_fence(line: str) -> bool:
    stripped = line.lstrip()
    return stripped.startswith("```") or stripped.startswith("~~~")


def _split_sections(body: str) -> list[dict[str, Any]]:
    """按二级标题切分章节，忽略代码块内的“#”注释行。"""
    sections: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    in_fence = False

    for line in body.splitlines():
        if _is_fence(line):
            in_fence = not in_fence
            if current is not None:
                current["lines"].append(line)
            continue

        if not in_fence and line.startswith("## "):
            if current is not None:
                sections.append(current)
            heading = line[3:].strip()
            match = SECTION_ID_RE.match(heading)
            if match:
                section, title = match.group(1).strip(), match.group(2).strip()
            else:
                section, title = heading, heading
            current = {"section": section, "title": title, "lines": []}
        elif current is not None:
            current["lines"].append(line)

    if current is not None:
        sections.append(current)
    return [s for s in sections if "\n".join(s["lines"]).strip()]


def _meta_list(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return "|".join(str(v) for v in value)
    return "" if value is None else str(value)


def build_sections() -> list[Document]:
    """DirectoryLoader 加载全部 Markdown，按章节切分成“父块”（每节一个）。"""
    if not KB_DIR.is_dir():
        raise SystemExit(f"知识库目录不存在：{KB_DIR}")

    loader = DirectoryLoader(
        str(KB_DIR),
        glob="**/*.md",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=False,
    )
    raw_docs = sorted(loader.load(), key=lambda d: str(d.metadata.get("source", "")))

    sections: list[Document] = []
    for raw in raw_docs:
        source_path = Path(str(raw.metadata.get("source", "")))
        frontmatter, body = _parse_frontmatter(raw.page_content)
        doc_title = str(frontmatter.get("title") or source_path.stem)
        topics = _meta_list(frontmatter.get("topics"))
        source_chapters = _meta_list(frontmatter.get("source_chapters"))

        for section in _split_sections(body):
            if SKIP_APPENDIX and ("原始章节" in section["title"] or "附录" in section["title"]):
                continue
            metadata = {
                "source": source_path.name,
                "source_path": source_path.as_posix(),
                "doc_title": doc_title,
                "section": section["section"],
                "section_title": section["title"],
                "topics": topics,
                "source_chapters": source_chapters,
                "parent_id": f"{source_path.name}::{section['section']}",
                "is_parent": True,
            }
            sections.append(
                Document(
                    page_content="\n".join(section["lines"]).strip(),
                    metadata=metadata,
                )
            )
    return sections


def _parent_content(section: Document) -> str:
    meta = section.metadata
    return f"{meta['section']} · {meta['section_title']}\n{section.page_content}"


def build_parents(sections: list[Document]) -> dict[str, Document]:
    """父块：完整章节内容，按 parent_id 索引，供 small-to-big 回取。"""
    parents: dict[str, Document] = {}
    for section in sections:
        parent_id = str(section.metadata["parent_id"])
        parents[parent_id] = Document(
            page_content=_parent_content(section),
            metadata=dict(section.metadata),
        )
    return parents


def build_documents(sections: list[Document] | None = None) -> list[Document]:
    """把每个父块切成子 chunk；子 chunk 带 parent_id，检索命中后回取父块。"""
    if sections is None:
        sections = build_sections()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "；", "！", "？", "，", " ", ""],
    )

    documents: list[Document] = []
    for section in sections:
        meta = section.metadata
        prefix = f"{meta['section']} · {meta['section_title']}\n"
        pieces = splitter.split_text(section.page_content)
        for index, piece in enumerate(pieces):
            documents.append(
                Document(
                    page_content=prefix + piece,
                    metadata={
                        **meta,
                        "is_parent": False,
                        "chunk_index": index,
                        "chunk_id": f"{meta['section']}#{index}",
                    },
                )
            )
    return documents


# ---------------------------------------------------------------------------
# Embedding 与索引
# ---------------------------------------------------------------------------

class LocalEmbeddings(Embeddings):
    """SentenceTransformer 包装：文档不加前缀，查询加 BGE 检索指令。"""

    def __init__(self, model_name: str, query_instruction: str = ""):
        self.model_name = model_name
        self.query_instruction = query_instruction
        try:
            self.model = SentenceTransformer(model_name, local_files_only=True)
        except Exception as exc:  # noqa: BLE001 - 回退到联网加载
            print(f"[提示] 本地未找到 embedding 模型，尝试联网加载：{exc}", file=sys.stderr)
            self.model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors = self.model.encode(
            list(texts),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        vector = self.model.encode(
            self.query_instruction + text,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist()


def make_embeddings() -> LocalEmbeddings:
    return LocalEmbeddings(EMBEDDING_MODEL, EMBEDDING_QUERY_INSTRUCTION)


def kb_fingerprint() -> dict[str, Any]:
    files: dict[str, list[int]] = {}
    for path in sorted(KB_DIR.rglob("*.md")):
        stat = path.stat()
        files[path.relative_to(KB_DIR).as_posix()] = [stat.st_size, stat.st_mtime_ns]
    return {
        "schema_version": 3,
        "embedding_model": EMBEDDING_MODEL,
        "embedding_query_instruction": EMBEDDING_QUERY_INSTRUCTION,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "files": files,
    }


def _index_meta_path() -> Path:
    return INDEX_DIR / "meta.json"


def index_is_fresh() -> bool:
    if not (INDEX_DIR / "index.faiss").exists() or not _index_meta_path().exists():
        return False
    if not (INDEX_DIR / "parents.json").exists():
        return False
    try:
        saved = json.loads(_index_meta_path().read_text(encoding="utf-8"))
    except Exception:
        return False
    return saved == kb_fingerprint()


def build_index() -> FAISS:
    sections = build_sections()
    documents = build_documents(sections)
    parents = build_parents(sections)
    if not documents:
        raise SystemExit("没有加载到任何知识库文档，请检查 agent-kb/ 目录。")

    file_count = len(list(KB_DIR.rglob("*.md")))
    print(
        f"[构建] {file_count} 个文件 → {len(parents)} 个父块 / {len(documents)} 个子 chunk，"
        f"正在计算向量…",
        file=sys.stderr,
    )
    store = FAISS.from_documents(documents, make_embeddings())
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    store.save_local(str(INDEX_DIR))
    (INDEX_DIR / "parents.json").write_text(
        json.dumps(
            {
                parent_id: {
                    "page_content": parent.page_content,
                    "metadata": parent.metadata,
                }
                for parent_id, parent in parents.items()
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    _index_meta_path().write_text(
        json.dumps(kb_fingerprint(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"[构建] 索引已保存到 {INDEX_DIR}（父块 {len(parents)} 个，子 chunk {len(documents)} 个）",
        file=sys.stderr,
    )
    return store


def get_index() -> FAISS:
    if index_is_fresh():
        return FAISS.load_local(
            str(INDEX_DIR),
            make_embeddings(),
            allow_dangerous_deserialization=True,
        )
    print("[索引] 索引不存在或知识库已变更，自动重建…", file=sys.stderr)
    return build_index()


# ---------------------------------------------------------------------------
# 检索
# ---------------------------------------------------------------------------

def make_filter(conditions: dict[str, str]) -> Callable[[dict[str, Any]], bool] | None:
    if not conditions:
        return None

    def _filter(metadata: dict[str, Any]) -> bool:
        for key, value in conditions.items():
            if value.lower() not in str(metadata.get(key, "")).lower():
                return False
        return True

    return _filter


STOPWORDS = {
    "的", "了", "是", "在", "和", "与", "及", "或", "也", "都", "就", "而",
    "什么", "怎么", "如何", "为什么", "哪些", "哪个", "是否", "可以", "需要",
    "一个", "一种", "这个", "那个", "我们", "你们", "他们", "它",
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is",
    "are", "was", "were", "be", "with", "what", "how", "why", "which",
}


@dataclass
class Hit:
    doc: Document
    score: float
    vector_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    parent_doc: Document | None = None

    @property
    def key(self) -> tuple[str, str, int]:
        meta = self.doc.metadata
        return (
            str(meta.get("source", "")),
            str(meta.get("section", "")),
            int(meta.get("chunk_index", 0)),
        )

    @property
    def context_doc(self) -> Document:
        """送给模型的内容：父子索引开启时用整节父块，否则用命中的子块。"""
        return self.parent_doc or self.doc


@dataclass
class RetrievalResult:
    hits: list[Hit]
    vector_best: float
    bm25_best: float
    mode: str
    parent_child: bool = False
    rerank_used: bool = False
    queries: list[str] = field(default_factory=list)


def tokenize_zh(text: str) -> list[str]:
    """jieba 中文分词；过滤停用词和标点，英文统一小写。"""
    tokens: list[str] = []
    for token in jieba.lcut(text.lower()):
        token = token.strip()
        if not token or token in STOPWORDS:
            continue
        if not re.search(r"[\w一-鿿]", token):
            continue
        tokens.append(token)
    return tokens


_BM25_CACHE: dict[int, tuple[BM25Okapi, list[Document]]] = {}
_PARENT_CACHE: dict[int, dict[str, Document]] = {}


def _load_parents(store: FAISS) -> dict[str, Document]:
    """加载父块；旧索引缺少 parents.json 时从知识库重建。"""
    cached = _PARENT_CACHE.get(id(store))
    if cached is not None:
        return cached

    path = INDEX_DIR / "parents.json"
    parents: dict[str, Document] = {}
    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        for parent_id, item in raw.items():
            parents[parent_id] = Document(
                page_content=str(item.get("page_content", "")),
                metadata=dict(item.get("metadata", {})),
            )
    else:
        for section in build_sections():
            parent_id = str(section.metadata["parent_id"])
            parents[parent_id] = Document(
                page_content=_parent_content(section),
                metadata=dict(section.metadata),
            )
    _PARENT_CACHE[id(store)] = parents
    return parents


def _bm25_corpus(store: FAISS) -> tuple[BM25Okapi, list[Document]]:
    """从 FAISS 的 docstore 取全部 chunk，构建进程内 BM25 索引。"""
    cached = _BM25_CACHE.get(id(store))
    if cached is not None:
        return cached

    docs = list(getattr(store.docstore, "_dict", {}).values())
    if not docs:
        docs = build_documents()
    docs.sort(
        key=lambda doc: (
            str(doc.metadata.get("source", "")),
            str(doc.metadata.get("section", "")),
            int(doc.metadata.get("chunk_index", 0)),
        )
    )
    tokenized = [tokenize_zh(doc.page_content) for doc in docs]
    bm25 = BM25Okapi(tokenized)
    _BM25_CACHE[id(store)] = (bm25, docs)
    return bm25, docs


def _vector_candidates(
    store: FAISS,
    query: str,
    candidate_n: int,
    metadata_filter: Callable[[dict[str, Any]], bool] | None,
    fetch_k: int,
) -> list[Hit]:
    pairs = store.similarity_search_with_score(
        query,
        k=candidate_n,
        filter=metadata_filter,
        fetch_k=fetch_k,
    )
    hits: list[Hit] = []
    for doc, distance in pairs:
        # embedding 已归一化：cos = 1 - d^2 / 2
        cosine = 1.0 - (float(distance) ** 2) / 2.0
        hits.append(Hit(doc=doc, score=cosine, vector_score=cosine))
    hits.sort(key=lambda hit: hit.score, reverse=True)
    return hits


def _bm25_candidates(
    store: FAISS,
    query: str,
    candidate_n: int,
    metadata_filter: Callable[[dict[str, Any]], bool] | None,
) -> list[Hit]:
    bm25, docs = _bm25_corpus(store)
    tokens = tokenize_zh(query)
    if not tokens:
        return []

    scores = bm25.get_scores(tokens)
    ranked = sorted(
        zip(docs, (float(score) for score in scores)),
        key=lambda item: item[1],
        reverse=True,
    )
    hits: list[Hit] = []
    for doc, score in ranked:
        if score <= 0:
            break
        if metadata_filter is not None and not metadata_filter(doc.metadata):
            continue
        hits.append(Hit(doc=doc, score=score, bm25_score=score))
        if len(hits) >= candidate_n:
            break
    return hits


def _rrf_fuse(
    vector_hits: list[Hit],
    bm25_hits: list[Hit],
    rrf_k: int,
    vector_weight: float = 1.0,
    bm25_weight: float = 1.0,
) -> list[Hit]:
    """加权 Reciprocal Rank Fusion：score = Σ weight / (k + rank)。"""
    fused_scores: dict[tuple[str, str, int], float] = {}
    fused_hits: dict[tuple[str, str, int], Hit] = {}

    for ranked, weight in ((vector_hits, vector_weight), (bm25_hits, bm25_weight)):
        for rank, hit in enumerate(ranked, 1):
            key = hit.key
            fused_scores[key] = fused_scores.get(key, 0.0) + weight / (rrf_k + rank)
            if key not in fused_hits:
                fused_hits[key] = hit
            else:
                existing = fused_hits[key]
                if existing.vector_score is None:
                    existing.vector_score = hit.vector_score
                if existing.bm25_score is None:
                    existing.bm25_score = hit.bm25_score

    fused: list[Hit] = []
    for key, score in sorted(fused_scores.items(), key=lambda item: item[1], reverse=True):
        hit = fused_hits[key]
        hit.rrf_score = score
        hit.score = score
        fused.append(hit)
    return fused


def _dedupe_sections(hits: list[Hit], top_k: int) -> list[Hit]:
    out: list[Hit] = []
    seen: set[str] = set()
    for hit in hits:
        meta = hit.doc.metadata
        key = str(meta.get("parent_id") or f"{meta.get('source', '')}::{meta.get('section', '')}")
        if key in seen:
            continue
        seen.add(key)
        out.append(hit)
        if len(out) >= top_k:
            break
    return out


_RERANKER_CACHE: dict[str, Any] = {}


def _get_reranker():
    if not RERANK_ENABLED:
        return None
    if "model" in _RERANKER_CACHE:
        return _RERANKER_CACHE["model"]
    try:
        from sentence_transformers import CrossEncoder

        try:
            model = CrossEncoder(RERANK_MODEL, max_length=512, local_files_only=True)
        except TypeError:
            model = CrossEncoder(RERANK_MODEL, max_length=512)
        _RERANKER_CACHE["model"] = model
    except Exception as exc:  # noqa: BLE001 - 精排不可用时不阻断检索
        print(f"[提示] reranker 加载失败，跳过精排：{exc}", file=sys.stderr)
        _RERANKER_CACHE["model"] = None
    return _RERANKER_CACHE["model"]


def retrieve(
    store: FAISS,
    query: str | list[str],
    top_k: int,
    metadata_filter: Callable[[dict[str, Any]], bool] | None = None,
    *,
    mode: str | None = None,
    fetch_k: int = 80,
    rrf_k: int | None = None,
    vector_weight: float | None = None,
    bm25_weight: float | None = None,
    use_parent: bool | None = None,
    use_rerank: bool | None = None,
    rerank_query: str | None = None,
    rerank_candidates: int | None = None,
) -> RetrievalResult:
    """向量 / BM25 / 混合检索；支持多查询 RRF 和 Cross-Encoder 精排。"""
    mode = (mode or RETRIEVAL_MODE).lower()
    if mode not in ("hybrid", "vector", "bm25"):
        raise SystemExit(f"未知检索模式：{mode}（可选 hybrid/vector/bm25）")
    rrf_k = RRF_K if rrf_k is None else rrf_k
    vector_weight = RRF_VECTOR_WEIGHT if vector_weight is None else vector_weight
    bm25_weight = RRF_BM25_WEIGHT if bm25_weight is None else bm25_weight
    use_parent = PARENT_CHILD_ENABLED if use_parent is None else use_parent
    use_rerank = RERANK_ENABLED if use_rerank is None else use_rerank
    rerank_candidates = RERANK_CANDIDATES if rerank_candidates is None else rerank_candidates

    if isinstance(query, str):
        queries = [query]
    else:
        queries = list(dict.fromkeys(q.strip() for q in query if q and q.strip()))
    if not queries:
        queries = [""]
    rerank_query = rerank_query or queries[0]

    candidate_n = (
        min(max(top_k * 4, 12), 30)
        if mode == "vector"
        else min(max(top_k * 5, 20), 40)
    )
    per_query_hits: list[list[Hit]] = []
    vector_best = 0.0
    bm25_best = 0.0

    for search_query in queries:
        if mode == "vector":
            vector_hits = _vector_candidates(
                store, search_query, candidate_n, metadata_filter, fetch_k
            )
            bm25_hits: list[Hit] = []
        else:
            vector_hits = (
                _vector_candidates(store, search_query, candidate_n, metadata_filter, fetch_k)
                if mode == "hybrid"
                else []
            )
            bm25_hits = _bm25_candidates(store, search_query, candidate_n, metadata_filter)

        if vector_hits:
            vector_best = max(vector_best, vector_hits[0].score)
        if bm25_hits:
            bm25_best = max(bm25_best, bm25_hits[0].score)

        if mode == "vector":
            per_query_hits.append(vector_hits)
        elif mode == "bm25":
            per_query_hits.append(bm25_hits)
        else:
            per_query_hits.append(
                _rrf_fuse(vector_hits, bm25_hits, rrf_k, vector_weight, bm25_weight)
            )

    if len(per_query_hits) == 1:
        candidates = per_query_hits[0]
    else:
        candidates = _rrf_fuse(per_query_hits[0], per_query_hits[1], rrf_k, 1.0, 1.0)
        for extra in per_query_hits[2:]:
            candidates = _rrf_fuse(candidates, extra, rrf_k, 1.0, 1.0)

    rerank_used = False
    reranker = _get_reranker() if use_rerank else None
    if reranker is not None and candidates:
        pool = candidates[: max(rerank_candidates, top_k)]
        try:
            base_scores = [hit.score for hit in pool]
            scores = reranker.predict(
                [(rerank_query, hit.doc.page_content) for hit in pool]
            )

            def _minmax(values: list[float]) -> list[float]:
                low, high = min(values), max(values)
                if high - low < 1e-9:
                    return [0.0 for _ in values]
                return [(value - low) / (high - low) for value in values]

            base_norm = _minmax(base_scores)
            rerank_values = [float(score) for score in scores]
            rerank_norm = _minmax(rerank_values)
            for hit, raw_score, base, reranked in zip(
                pool, rerank_values, base_norm, rerank_norm
            ):
                hit.rerank_score = raw_score
                hit.score = (1.0 - RERANK_BLEND) * base + RERANK_BLEND * reranked
            pool.sort(key=lambda hit: hit.score, reverse=True)
            candidates = pool + candidates[len(pool):]
            rerank_used = True
        except Exception as exc:  # noqa: BLE001 - 精排失败不影响基础检索
            print(f"[提示] 精排失败，使用融合排序：{exc}", file=sys.stderr)

    hits = _dedupe_sections(candidates, top_k)

    if use_parent and hits:
        parents = _load_parents(store)
        for hit in hits:
            hit.parent_doc = parents.get(str(hit.doc.metadata.get("parent_id", "")))

    return RetrievalResult(
        hits=hits,
        vector_best=vector_best,
        bm25_best=bm25_best,
        mode=mode,
        parent_child=use_parent,
        rerank_used=rerank_used,
        queries=queries,
    )


def has_evidence(result: RetrievalResult, threshold: float = DEFAULT_THRESHOLD) -> bool:
    """判断检索结果是否足以进入生成；向量看余弦，BM25 看是否有正分命中。"""
    if not result.hits:
        return False
    if result.mode == "vector":
        return result.vector_best >= threshold
    if result.mode == "bm25":
        return result.bm25_best > 0
    return result.vector_best >= threshold or result.bm25_best > 0


# ---------------------------------------------------------------------------
# 生成与后处理
# ---------------------------------------------------------------------------

def make_llm() -> ChatAnthropic:
    if not API_KEY:
        raise SystemExit(
            "缺少 API Key：请在 .env 中设置 ANTHROPIC_API_KEY（或 ANTHROPIC_AUTH_TOKEN）。"
        )
    return ChatAnthropic(
        model=CHAT_MODEL,
        base_url=BASE_URL,
        api_key=API_KEY,
        max_tokens=2048,
        temperature=0,
        timeout=180,
        max_retries=2,
    )


def build_user_prompt(question: str, hits: list[Hit]) -> str:
    blocks: list[str] = []
    for index, hit in enumerate(hits, 1):
        doc = hit.context_doc
        meta = doc.metadata
        blocks.append(
            f"【资料 {index}】来源: {meta['source']} 第{meta['section']}节 · "
            f"{meta['section_title']}\n{doc.page_content}"
        )
    return "【检索资料】\n\n" + "\n\n".join(blocks) + f"\n\n【问题】\n{question}"


def _extract_text(message: Any) -> str:
    """ChatAnthropic 返回的 content 可能是块列表，只取 text 块。"""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
        return "".join(parts)
    return str(content)


def is_refusal(text: str) -> bool:
    stripped = text.strip()
    if REFUSAL in stripped:
        return True
    compact = re.sub(r"\s+", "", stripped)
    return len(compact) <= 100 and any(p in compact for p in REFUSAL_PHRASES)


def _parse_json_object(text: str) -> dict[str, Any]:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return {}
    try:
        data = json.loads(match.group(0))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def rewrite_query(question: str, llm: ChatAnthropic | None = None) -> str:
    """把口语化/指代不清的问题改写成适合检索的查询；失败时返回原问题。"""
    prompt = (
        "把下面的用户问题改写成适合知识库检索的中文查询。\n"
        "规则：只改写表达，不回答问题，不新增事实或约束；"
        "保留专有名词、英文术语、章节 ID 和数字；"
        "补全指代但不要猜测未知信息；如果问题已经清楚，原样返回。"
        "只输出改写后的查询，不要解释、不要引号。\n"
        f"用户问题：{question}"
    )
    try:
        llm = llm or make_llm()
        response = llm.invoke(
            [
                SystemMessage(content="你是查询改写器，只输出改写后的查询。"),
                HumanMessage(content=prompt),
            ]
        )
        text = _extract_text(response).strip()
        first_line = text.splitlines()[0].strip() if text else ""
        first_line = first_line.strip("`\"'“”")
        first_line = re.sub(
            r"^(改写后|改写|检索查询|query)\s*[:：]\s*",
            "",
            first_line,
            flags=re.IGNORECASE,
        ).strip()
        if first_line and len(first_line) <= 300:
            return first_line
    except Exception:
        pass
    return question


def evidence_sufficient(
    question: str,
    hits: list[Hit],
    llm: ChatAnthropic | None = None,
) -> bool | None:
    """Self-RAG 风格证据门：资料是否足以回答核心问题；None 表示无法判断。"""
    if not hits:
        return False
    blocks: list[str] = []
    for index, hit in enumerate(hits, 1):
        doc = hit.context_doc
        meta = doc.metadata
        blocks.append(
            f"【资料 {index}】来源: {meta['source']} 第{meta['section']}节 · "
            f"{meta['section_title']}\n{doc.page_content}"
        )
    context = "\n\n".join(blocks)
    prompt = (
        "你是证据审查器。判断【检索资料】是否足以回答【用户问题】的核心要求。\n"
        "规则：\n"
        "1. 只有当问题的核心答案（用户最想知道的结论或操作）在资料中找不到时，"
        "才判为 insufficient。\n"
        "2. 如果资料覆盖了核心内容，只是缺少某个次要细节（少一个数字、少一个边界条件、"
        "少一个例子），判为 sufficient，并在 reason 中说明缺口。\n"
        "3. 如果问题明确要求某个具体字段、公式、参数、版本号、代码或表结构，"
        "而资料完全没有给出这个核心项，判为 insufficient。\n"
        "4. 不要因为资料没有逐条覆盖问题的所有子问题就判 insufficient；"
        "看核心要求是否被满足。\n"
        '只输出 JSON：{"sufficient": true, "reason": "一句话"} 或 '
        '{"sufficient": false, "reason": "一句话"}。\n'
        f"【用户问题】\n{question}\n\n【检索资料】\n{context}"
    )
    try:
        llm = llm or make_llm()
        response = llm.invoke(
            [
                SystemMessage(content="你是严谨的证据审查器，只输出 JSON。"),
                HumanMessage(content=prompt),
            ]
        )
        data = _parse_json_object(_extract_text(response))
        value = data.get("sufficient")
        if isinstance(value, bool):
            return value
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in ("true", "yes", "sufficient", "是", "足够"):
                return True
            if lowered in ("false", "no", "insufficient", "否", "不足"):
                return False
    except Exception:
        pass
    return None


def answer_question(question: str, hits: list[Hit]) -> str:
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=build_user_prompt(question, hits)),
    ]
    try:
        response = make_llm().invoke(messages)
    except Exception as exc:  # noqa: BLE001 - 给出可读错误
        raise SystemExit(f"[错误] 调用模型失败：{exc}") from exc
    return _extract_text(response)


def _allowed_citations(hits: list[Hit]) -> dict[tuple[str, str], str]:
    allowed: dict[tuple[str, str], str] = {}
    for hit in hits:
        meta = hit.context_doc.metadata
        allowed[(str(meta["source"]), str(meta["section"]))] = (
            f"{meta['source']} 第{meta['section']}节"
        )
    return allowed


def postprocess(answer: str, hits: list[Hit]) -> str:
    """统一引用格式并保证回答末尾一定带来源；无法确认来源时回退到最佳命中。"""
    answer = answer.strip()
    if not answer or is_refusal(answer):
        return REFUSAL

    allowed = _allowed_citations(hits)
    citations: list[str] = []
    for raw in CITE_BLOCK_RE.findall(answer):
        match = CITE_PARSE_RE.search(raw)
        if not match:
            continue
        source = Path(match.group(1).strip().strip("`")).name
        section = match.group(2).strip().strip("`")
        label = allowed.get((source, section))
        if label and label not in citations:
            citations.append(label)

    body = re.sub(r"[ \t]+\n", "\n", CITE_BLOCK_RE.sub("", answer)).strip()
    # 清理模型输出被截断的半截引用标记，例如末尾只剩 "[来源:"
    body = re.sub(r"\[\s*来源\s*[:：]\s*", "", body).strip()
    body = re.sub(r"\n{3,}", "\n\n", body)
    if not body:
        body = answer

    if not citations:
        best = hits[0].context_doc.metadata
        citations = [f"{best['source']} 第{best['section']}节"]

    return body + "\n\n" + " ".join(f"[来源: {label}]" for label in citations)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_conditions(args: argparse.Namespace) -> dict[str, str]:
    conditions: dict[str, str] = {}
    if args.source:
        conditions["source"] = args.source
    if args.section:
        conditions["section"] = args.section
    for item in args.filter or []:
        if "=" not in item:
            raise SystemExit(f"--filter 需要 KEY=VALUE 格式，收到：{item}")
        key, value = item.split("=", 1)
        key, value = key.strip(), value.strip()
        if not key:
            raise SystemExit(f"--filter 的 KEY 不能为空：{item}")
        conditions[key] = value
    return conditions


def _print_hits(result: RetrievalResult, threshold: float) -> None:
    print(
        f"[检索] 模式={result.mode} | 父块={'开' if result.parent_child else '关'} | "
        f"精排={'开' if result.rerank_used else '关'} | "
        f"精排权重={RERANK_BLEND} | "
        f"查询数={len(result.queries)} | 命中 {len(result.hits)} 个章节 | "
        f"向量最高余弦={result.vector_best:.3f} | BM25最高分={result.bm25_best:.2f} | "
        f"RRF k={RRF_K} wv={RRF_VECTOR_WEIGHT} wb={RRF_BM25_WEIGHT} | "
        f"阈值={threshold:.2f}",
        file=sys.stderr,
    )
    for hit in result.hits:
        meta = hit.doc.metadata
        details: list[str] = [f"child={len(hit.doc.page_content)}字"]
        if hit.parent_doc is not None:
            details.append(f"parent={len(hit.parent_doc.page_content)}字")
        if hit.vector_score is not None:
            details.append(f"vec={hit.vector_score:.3f}")
        if hit.bm25_score is not None:
            details.append(f"bm25={hit.bm25_score:.2f}")
        if hit.rrf_score is not None:
            details.append(f"rrf={hit.rrf_score:.4f}")
        if hit.rerank_score is not None:
            details.append(f"rerank={hit.rerank_score:.3f}")
            details.append(f"blend={hit.score:.3f}")
        print(
            f"  {meta['section']:<13} {str(meta['section_title'])[:36]}  "
            f"({meta['source']})  {' '.join(details)}",
            file=sys.stderr,
        )


def cmd_build(_args: argparse.Namespace) -> int:
    build_index()
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    question = " ".join(args.question).strip()
    if not question:
        raise SystemExit("问题不能为空。")

    llm = make_llm()
    search_query = rewrite_query(question, llm) if args.query_rewrite else question
    queries = [question]
    if search_query != question:
        queries.append(search_query)
    if args.debug:
        print(f"[查询] 原文={question}", file=sys.stderr)
        print(f"[查询] 改写={search_query}", file=sys.stderr)
        print(f"[查询] 检索列表={queries}", file=sys.stderr)

    store = get_index()
    conditions = _parse_conditions(args)
    result = retrieve(
        store,
        queries,
        max(1, args.k),
        make_filter(conditions),
        mode=args.retrieval,
        use_parent=args.parent_child,
        use_rerank=args.rerank,
        rerank_query=question,
    )

    if args.debug:
        _print_hits(result, args.threshold)

    if not has_evidence(result, args.threshold):
        print(REFUSAL)
        return 0

    if args.evidence_gate:
        sufficient = evidence_sufficient(question, result.hits, llm)
        if args.debug:
            print(f"[证据门] 足够={sufficient}", file=sys.stderr)
        if sufficient is False:
            print(REFUSAL)
            return 0

    answer = answer_question(question, result.hits)
    print(postprocess(answer, result.hits))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RAG：FAISS 向量 + BM25 关键词 + RRF 融合 + DashScope/Anthropic 兼容模型",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_parser = subparsers.add_parser("build", help="重建 FAISS 索引")
    build_parser.set_defaults(func=cmd_build)

    ask_parser = subparsers.add_parser("ask", help="提问")
    ask_parser.add_argument("question", nargs="+", help="问题（可不用引号）")
    ask_parser.add_argument("-k", type=int, default=DEFAULT_TOP_K, help="检索章节数")
    ask_parser.add_argument("--source", help="按文件名子串过滤，如 07-RAG")
    ask_parser.add_argument("--section", help="按章节 ID 子串过滤，如 RAG-10")
    ask_parser.add_argument(
        "--retrieval",
        choices=("hybrid", "vector", "bm25"),
        default=RETRIEVAL_MODE,
        help="检索模式：hybrid=向量+BM25+RRF（默认），vector=仅向量，bm25=仅关键词",
    )
    ask_parser.add_argument(
        "--parent-child",
        action=argparse.BooleanOptionalAction,
        default=PARENT_CHILD_ENABLED,
        help="命中子块后返回整节父块（默认开启；用 --no-parent-child 关闭）",
    )
    ask_parser.add_argument(
        "--query-rewrite",
        action=argparse.BooleanOptionalAction,
        default=QUERY_REWRITE_ENABLED,
        help="用 LLM 改写查询，并和原问题一起检索（默认开启）",
    )
    ask_parser.add_argument(
        "--rerank",
        action=argparse.BooleanOptionalAction,
        default=RERANK_ENABLED,
        help="用 Cross-Encoder 精排（默认开启）",
    )
    ask_parser.add_argument(
        "--evidence-gate",
        action=argparse.BooleanOptionalAction,
        default=EVIDENCE_GATE_ENABLED,
        help="生成前判断证据是否充分，不足则拒答（默认开启）",
    )
    ask_parser.add_argument(
        "--filter",
        action="append",
        metavar="KEY=VALUE",
        help="任意元数据过滤（可重复），如 --filter topics=RAG",
    )
    ask_parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="余弦相似度阈值，低于则拒答",
    )
    ask_parser.add_argument("--debug", action="store_true", help="在 stderr 显示检索明细")
    ask_parser.set_defaults(func=cmd_ask)
    return parser


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())