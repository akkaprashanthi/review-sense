import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import MiniBatchKMeans

def discover_complaint_themes(df: pd.DataFrame, max_themes: int = 8):
    if df is None or df.empty:
        return {"clusters": [], "counts": {}, "summary": "No reviews available."}

    negative_mask = pd.Series(False, index=df.index)
    if "text_sentiment" in df:
        negative_mask = df["text_sentiment"].eq("Negative")
    elif "rating" in df:
        negative_mask = pd.to_numeric(df["rating"], errors="coerce") <= 2

    candidates = df.loc[negative_mask].copy()
    if len(candidates) < 4:
        candidates = df.copy()

    candidates["review_text"] = candidates["review_text"].fillna("").astype(str).str.strip()
    candidates = candidates[candidates["review_text"] != ""].drop_duplicates(subset=["review_text"])
    candidates = candidates.reset_index(drop=True)

    texts = candidates["review_text"].tolist()

    if len(texts) < 2:
        return {"clusters": [], "counts": {}, "summary": "Insufficient reviews for theme clustering."}

    vectorizer = TfidfVectorizer(stop_words="english", max_features=3000, ngram_range=(1, 2), min_df=1)
    matrix = vectorizer.fit_transform(texts)
    k = min(max_themes, max(1, len(texts) // 20), len(texts))

    if k < 2:
        labels = [0] * len(texts)
    else:
        model = MiniBatchKMeans(n_clusters=k, random_state=42, n_init=5, batch_size=64)
        labels = model.fit_predict(matrix)

    terms = vectorizer.get_feature_names_out()
    clusters = []
    counts = {}

    for cluster_id in sorted(set(labels)):
        ids = [i for i, label in enumerate(labels) if label == cluster_id]
        cluster_matrix = matrix[ids].mean(axis=0)
        ranked = cluster_matrix.A1.argsort()[::-1][:5]
        theme_terms = [terms[i] for i in ranked if len(str(terms[i]).strip()) >= 3]
        if not theme_terms:
            continue

        name = " / ".join(theme_terms[:3]).title()
        representative = candidates.iloc[ids].copy()
        if "rating" in representative:
            representative = representative.assign(_rating=pd.to_numeric(representative["rating"], errors="coerce")).sort_values("_rating", na_position="last")

        reviews = representative.head(3)["review_text"].tolist()
        count = len(ids)
        counts[name] = count
        clusters.append({"name": name, "terms": theme_terms, "count": count, "representative_reviews": reviews})

    clusters.sort(key=lambda c: c["count"], reverse=True)
    counts = dict(sorted(counts.items(), key=lambda item: item[1], reverse=True))
    if not clusters:
        return {"clusters": [], "counts": {}, "summary": "No meaningful complaint themes could be identified."}

    return {"clusters": clusters, "counts": counts, "summary": f"Discovered {len(clusters)} complaint-theme clusters from {len(texts)} candidate reviews."}
