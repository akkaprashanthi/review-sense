from pathlib import Path
import hashlib
import json
import faiss
import numpy as np
import pandas as pd

INDEX_FILE = "reviews.faiss"
META_FILE = "reviews_meta.parquet"

def dataset_fingerprint(df: pd.DataFrame) -> str:
    relevant_columns = [column for column in ("review_id", "review_text", "product", "rating", "date", "category") if column in df]
    payload = df[relevant_columns].fillna("").astype(str).to_csv(index=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]

def build_or_load_index(df: pd.DataFrame, embeddings: np.ndarray, vector_dir: Path, model_name: str):
    vector_dir.mkdir(parents=True, exist_ok=True)
    fp = dataset_fingerprint(df)
    info_path = vector_dir / "index_info.json"
    index_path = vector_dir / INDEX_FILE
    meta_path = vector_dir / META_FILE
    embeddings = np.asarray(embeddings, dtype="float32")
    faiss.normalize_L2(embeddings)

    reusable = False
    if info_path.exists():
        try:
            info = json.loads(info_path.read_text())
            reusable = info.get("fingerprint") == fp and info.get("model") == model_name
        except Exception:
            reusable = False

    if reusable and index_path.exists() and meta_path.exists():
        index = faiss.read_index(str(index_path))
        metadata = pd.read_parquet(meta_path)
        return index, metadata

    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, str(index_path))
    df.to_parquet(meta_path, index=False)
    info_path.write_text(json.dumps({"fingerprint": fp, "model": model_name, "count": len(df)}))
    return index, df.copy()

def search(index, query_embedding: np.ndarray, metadata: pd.DataFrame, top_k: int = 5, similarity_threshold: float = 0.35):
    if metadata is None or metadata.empty:
        return []
    if top_k <= 0:
        raise ValueError("top_k must be greater than zero.")
    if not 0.0 <= similarity_threshold <= 1.0:
        raise ValueError("similarity_threshold must be between 0.0 and 1.0.")
    query_embedding = np.asarray(query_embedding, dtype="float32").reshape(1, -1)
    faiss.normalize_L2(query_embedding)
    k = min(max(top_k, 1), len(metadata))
    scores, ids = index.search(query_embedding, k)
    rows = []
    for score, idx in zip(scores[0], ids[0]):
        if idx < 0:
            continue
        if float(score) < similarity_threshold:
            continue
        row = metadata.iloc[int(idx)].to_dict()
        row["relevance_score"] = float(score)
        row["source_id"] = str(row.get("review_id", int(idx)))
        rows.append(row)
    return rows
