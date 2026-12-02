import re
from collections import Counter
import numpy as np


def tokenize(text: str):
    return re.findall(r"[a-z0-9]+", str(text).lower())


def hybrid_rank(question: str, semantic_results: list[dict], metadata, candidate_multiplier: int = 4):
    """Combine semantic cosine results with lightweight BM25-style lexical ranking."""
    if not semantic_results:
        return []

    query_terms = tokenize(question)
    if not query_terms:
        return semantic_results

    docs = metadata["review_text"].fillna("").astype(str).tolist()
    tokenized = [tokenize(doc) for doc in docs]
    lengths = np.array([len(doc) for doc in tokenized], dtype=float)
    avg_length = float(lengths.mean()) if len(lengths) else 1.0
    doc_freq = Counter(term for terms in tokenized for term in set(terms))
    n_docs = len(tokenized)

    def bm25_score(row):
        source_id = str(row.get("source_id", row.get("review_id", "")))
        try:
            idx = int(source_id)
        except (TypeError, ValueError):
            idx = next((i for i, value in enumerate(metadata["review_id"].astype(str).tolist()) if value == source_id), -1)
        if idx < 0 or idx >= n_docs:
            return 0.0
        terms = tokenized[idx]
        counts = Counter(terms)
        score = 0.0
        for term in set(query_terms):
            freq = counts.get(term, 0)
            if not freq:
                continue
            idf = np.log(1.0 + (n_docs - doc_freq.get(term, 0) + 0.5) / (doc_freq.get(term, 0) + 0.5))
            denominator = freq + 1.2 * (1 - 0.75 + 0.75 * lengths[idx] / max(avg_length, 1.0))
            score += idf * (freq * 2.2) / denominator
        return float(score)

    scored = []
    for rank, original_row in enumerate(semantic_results, 1):
        row = original_row.copy()
        row["semantic_rank"] = rank
        row["lexical_score"] = bm25_score(row)
        row["relevance_score"] = float(row.get("relevance_score", 0.0))
        row["hybrid_score"] = 0.55 * row["relevance_score"] + 0.45 * min(row["lexical_score"] / 5.0, 1.0)
        scored.append(row)
    return sorted(scored, key=lambda r: r["hybrid_score"], reverse=True)
