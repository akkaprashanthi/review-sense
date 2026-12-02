import json
from pathlib import Path

from src.embeddings import generate_embeddings
from src.vector_store import search
from src.evaluation import precision_at_k, recall_at_k, reciprocal_rank


def inspect_retrieval(index, metadata, embedding_model, evaluation_path, k=5, threshold=0.35):
    evaluation_path = Path(evaluation_path)
    queries = json.loads(evaluation_path.read_text())
    rows = []
    baseline_metrics = []
    hybrid_metrics = []

    for query in queries:
        question = query["question"]
        relevant = [str(value) for value in query["relevant_ids"]]
        query_embedding = generate_embeddings([question], embedding_model)[0]

        baseline_results = search(index, query_embedding, metadata, k, query.get("threshold", threshold))
        baseline_ids = [str(row.get("source_id", row.get("review_id", ""))) for row in baseline_results]

        # Hybrid reranking remains in ReviewRetriever; import lazily to keep this module lightweight.
        from src.retriever import ReviewRetriever
        retriever = ReviewRetriever(index, metadata, embedding_model)
        hybrid_results = retriever.retrieve(question, k, query.get("threshold", threshold))
        hybrid_ids = [str(row.get("source_id", row.get("review_id", ""))) for row in hybrid_results]

        baseline_precision = precision_at_k(relevant, baseline_ids, k)
        baseline_recall = recall_at_k(relevant, baseline_ids, k)
        baseline_rr = reciprocal_rank(relevant, baseline_ids)
        hybrid_precision = precision_at_k(relevant, hybrid_ids, k)
        hybrid_recall = recall_at_k(relevant, hybrid_ids, k)
        hybrid_rr = reciprocal_rank(relevant, hybrid_ids)

        baseline_metrics.append((baseline_precision, baseline_recall, baseline_rr))
        hybrid_metrics.append((hybrid_precision, hybrid_recall, hybrid_rr))

        rows.append({
            "question": question,
            "expected_ids": relevant,
            "baseline_ids": baseline_ids,
            "baseline_matches": [value for value in baseline_ids if value in set(relevant)],
            "hybrid_ids": hybrid_ids,
            "hybrid_matches": [value for value in hybrid_ids if value in set(relevant)],
            "baseline_precision": baseline_precision,
            "baseline_recall": baseline_recall,
            "baseline_mrr": baseline_rr,
            "hybrid_precision": hybrid_precision,
            "hybrid_recall": hybrid_recall,
            "hybrid_mrr": hybrid_rr,
        })

    n = len(rows) or 1
    return {
        "rows": rows,
        "baseline": {
            "precision_at_k": sum(v[0] for v in baseline_metrics) / n,
            "recall_at_k": sum(v[1] for v in baseline_metrics) / n,
            "mrr": sum(v[2] for v in baseline_metrics) / n,
            "k": k,
        },
        "hybrid": {
            "precision_at_k": sum(v[0] for v in hybrid_metrics) / n,
            "recall_at_k": sum(v[1] for v in hybrid_metrics) / n,
            "mrr": sum(v[2] for v in hybrid_metrics) / n,
            "k": k,
        },
    }
