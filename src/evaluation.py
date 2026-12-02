def precision_at_k(relevant_ids, retrieved_ids, k):
    relevant = {str(value) for value in relevant_ids}
    if k <= 0:
        return 0.0
    retrieved = [str(value) for value in retrieved_ids[:k]]
    if not retrieved:
        return 0.0
    hits = sum(1 for review_id in retrieved if review_id in relevant)
    return hits / len(retrieved)


def recall_at_k(relevant_ids, retrieved_ids, k):
    relevant = {str(value) for value in relevant_ids}
    if not relevant:
        return 0.0
    hits = sum(1 for review_id in retrieved_ids[:k] if str(review_id) in relevant)
    return hits / len(relevant)


def reciprocal_rank(relevant_ids, retrieved_ids):
    relevant = {str(value) for value in relevant_ids}
    for rank, review_id in enumerate(retrieved_ids, 1):
        if str(review_id) in relevant:
            return 1.0 / rank
    return 0.0


def evaluate_queries(queries, retriever, k=5):
    precisions, recalls, rr = [], [], []
    for query in queries:
        retrieved = retriever.retrieve(query["question"], top_k=k, similarity_threshold=query.get("threshold", 0.35))
        ids = [str(r.get("source_id", r.get("review_id", i))) for i, r in enumerate(retrieved)]
        precisions.append(precision_at_k(query["relevant_ids"], ids, k))
        recalls.append(recall_at_k(query["relevant_ids"], ids, k))
        rr.append(reciprocal_rank(query["relevant_ids"], ids))
    n = len(queries) or 1
    return {
        "precision_at_k": sum(precisions) / n,
        "recall_at_k": sum(recalls) / n,
        "mrr": sum(rr) / n,
        "k": k,
        "query_count": len(queries),
    }


def answer_grounding(answer: str, retrieved_reviews):
    evidence_text = " ".join(str(r.get("review_text", "")).lower() for r in retrieved_reviews)
    answer_words = [word for word in str(answer).lower().replace("[", " ").replace("]", " ").split() if len(word) > 5]
    if not answer_words:
        return {"answer_relevance": 0.0, "faithfulness": 0.0, "unsupported_claim_words": []}
    matched = sum(1 for word in answer_words if word in evidence_text)
    return {
        "answer_relevance": 0.0,
        "faithfulness": round(matched / len(answer_words), 4),
        "unsupported_claim_words": [word for word in answer_words if word not in evidence_text][:20],
    }
