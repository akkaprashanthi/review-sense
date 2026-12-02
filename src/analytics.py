import pandas as pd


def rating_statistics(df: pd.DataFrame):
    ratings = pd.to_numeric(df["rating"], errors="coerce")
    return {
        "total": int(len(df)),
        "average": float(ratings.mean()) if ratings.notna().any() else 0.0,
        "positive": int((ratings >= 4).sum()),
        "neutral": int((ratings == 3).sum()),
        "negative": int((ratings <= 2).sum()),
        "rating_counts": ratings.value_counts().reindex([1,2,3,4,5], fill_value=0).to_dict(),
    }

def product_statistics(df: pd.DataFrame):
    ratings = pd.to_numeric(df["rating"], errors="coerce")
    temp = df.assign(_rating=ratings)
    return temp.groupby("product", dropna=False).agg(reviews=("review_text", "count"), average_rating=("_rating", "mean")).reset_index().sort_values(["average_rating", "reviews"], ascending=False)
