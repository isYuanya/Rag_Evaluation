"""
RAG Pipeline — 文档处理 · 多策略检索 · LLM 生成

支持三种检索模式:
  - keyword  : 基于关键词匹配 (BM25 风格)
  - semantic : 基于余弦相似度的暴力语义搜索
  - faiss    : 基于 FAISS 索引的向量检索
"""

import re
import pickle
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim
import faiss

from config import (
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    TOP_K,
    INDEX_PATH,
    CHUNKS_PATH,
)


# ═══════════════════════════════════════════════════
# 文档处理
# ═══════════════════════════════════════════════════

def load_pdf_text(pdf_path: str) -> str:
    """从 PDF 提取纯文本"""
    from pypdf import PdfReader
    reader = PdfReader(pdf_path)
    texts = []
    for page in reader.pages:
        t = page.extract_text()
        if t:
            texts.append(t)
    return "\n".join(texts)


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """将文本切分为重叠的片段"""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += (chunk_size - overlap)
    return chunks


# ═══════════════════════════════════════════════════
# 嵌入模型 (懒加载单例)
# ═══════════════════════════════════════════════════

_embedding_model = None


def get_embedding_model() -> SentenceTransformer:
    global _embedding_model
    if _embedding_model is None:
        from config import HF_ENDPOINT
        import os
        if HF_ENDPOINT:
            os.environ["HF_ENDPOINT"] = HF_ENDPOINT

        # 优先使用本地缓存, 避免 HuggingFace 网络超时
        try:
            _embedding_model = SentenceTransformer(
                EMBEDDING_MODEL, local_files_only=True
            )
        except Exception:
            # 本地无缓存时走镜像下载
            _embedding_model = SentenceTransformer(EMBEDDING_MODEL)
    return _embedding_model


# ═══════════════════════════════════════════════════
# 向量索引构建
# ═══════════════════════════════════════════════════

def build_index(chunks: list[str]) -> tuple[faiss.IndexFlatL2, np.ndarray]:
    """为 chunks 构建 FAISS 索引，返回 (index, embeddings_matrix)"""
    model = get_embedding_model()
    embeddings = model.encode(chunks, show_progress_bar=True)
    embeddings = np.array(embeddings, dtype=np.float32)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    return index, embeddings


def save_artifacts(chunks: list[str], index: faiss.IndexFlatL2):
    """持久化 chunks 和 FAISS 索引"""
    faiss.write_index(index, str(INDEX_PATH))
    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(chunks, f)


def load_artifacts() -> tuple[faiss.IndexFlatL2, list[str]]:
    """加载已持久化的 artifacts"""
    index = faiss.read_index(str(INDEX_PATH))
    with open(CHUNKS_PATH, "rb") as f:
        chunks = pickle.load(f)
    return index, chunks


# ═══════════════════════════════════════════════════
# 三种检索策略
# ═══════════════════════════════════════════════════

def retrieve_keyword(query: str, chunks: list[str], top_k: int = TOP_K) -> list[dict]:
    """
    关键词检索：对 query 分词，按命中词数 + 命中密度打分。
    返回 [{chunk, score}, ...]
    """
    keywords = set(re.findall(r"[\w一-鿿]+", query.lower()))
    if not keywords:
        return [{"chunk": c, "score": 0.0} for c in chunks[:top_k]]

    scored = []
    for chunk in chunks:
        chunk_lower = chunk.lower()
        hits = sum(1 for kw in keywords if kw in chunk_lower)
        if hits > 0:
            # 命中密度 = 命中词数 / chunk 长度 (避免长文本天然优势)
            density = hits / max(len(chunk_lower), 1) * 1000
            scored.append({"chunk": chunk, "score": round(hits + density, 4)})
        else:
            scored.append({"chunk": chunk, "score": 0.0})

    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


def retrieve_semantic(query: str, chunks: list[str], top_k: int = TOP_K) -> list[dict]:
    """
    语义检索：embedding 余弦相似度暴力搜索。
    返回 [{chunk, score}, ...]
    """
    model = get_embedding_model()
    query_vec = model.encode([query])
    chunk_vecs = model.encode(chunks)

    sims = cos_sim(query_vec, chunk_vecs)[0]  # shape: (num_chunks,)
    results = []
    for i, sim in enumerate(sims):
        results.append({"chunk": chunks[i], "score": round(float(sim), 4)})

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]


def retrieve_faiss(query: str, index: faiss.IndexFlatL2, chunks: list[str], top_k: int = TOP_K) -> list[dict]:
    """
    FAISS 检索：L2 距离，距离越小越相关。
    返回 [{chunk, score}, ...] (score 转为越大越好)
    """
    model = get_embedding_model()
    query_vec = model.encode([query])
    query_vec = np.array(query_vec, dtype=np.float32)

    distances, indices = index.search(query_vec, top_k)

    results = []
    for dist, idx in zip(distances[0], indices[0]):
        if idx >= 0 and idx < len(chunks):
            # L2 距离 → 相似度分数 (距离越小分数越高)
            score = round(1.0 / (1.0 + float(dist)), 4)
            results.append({"chunk": chunks[idx], "score": score})

    return results


# ═══════════════════════════════════════════════════
# LLM 生成
# ═══════════════════════════════════════════════════

def generate_answer(
    question: str,
    contexts: list[str],
    client,
    model: str = "deepseek-chat",
) -> str:
    """基于检索到的上下文，调用 LLM 生成答案"""
    context_text = "\n\n---\n\n".join(contexts)

    system_prompt = (
        "你是一个基于知识库的问答助手。请严格根据以下提供的上下文回答问题。"
        "如果上下文中没有足够信息，请如实说'根据现有资料无法回答'，不要编造。"
    )

    user_prompt = (
        f"【上下文】\n{context_text}\n\n"
        f"【问题】\n{question}\n\n"
        f"请基于以上上下文回答问题："
    )

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            max_tokens=1024,
        )
        return resp.choices[0].message.content
    except Exception as e:
        return f"[生成失败] {e}"


# ═══════════════════════════════════════════════════
# 完整 RAG 问答 (便捷方法)
# ═══════════════════════════════════════════════════

def rag_query(
    question: str,
    chunks: list[str],
    index: faiss.IndexFlatL2,
    client,
    mode: str = "faiss",
    top_k: int = TOP_K,
    model: str = "deepseek-chat",
) -> dict:
    """
    一次完整的 RAG 问答。
    mode: "keyword" | "semantic" | "faiss"
    返回 {question, contexts, answer, mode}
    """
    if mode == "keyword":
        results = retrieve_keyword(question, chunks, top_k)
    elif mode == "semantic":
        results = retrieve_semantic(question, chunks, top_k)
    else:  # faiss
        results = retrieve_faiss(question, index, chunks, top_k)

    contexts = [r["chunk"] for r in results]
    scores = [r["score"] for r in results]

    answer = generate_answer(question, contexts, client, model)

    return {
        "question": question,
        "contexts": contexts,
        "context_scores": scores,
        "answer": answer,
        "mode": mode,
    }
