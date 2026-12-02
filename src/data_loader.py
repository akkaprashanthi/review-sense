from pathlib import Path
import pandas as pd

REVIEW_COLUMN_ALIASES = {
    "review_text": ["review_text", "review", "text", "body", "comment", "feedback", "customer_review"],
    "product": ["product", "product_name", "item", "product_title", "title"],
    "rating": ["rating", "stars", "score", "overall_rating"],
    "date": ["date", "review_date", "timestamp", "created_at"],
    "category": ["category", "product_category", "department", "type"],
}

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    lowered = {str(c).strip().lower().replace(" ", "_"): c for c in df.columns}
    result = pd.DataFrame(index=df.index)
    for target, aliases in REVIEW_COLUMN_ALIASES.items():
        found = next((lowered[a] for a in aliases if a in lowered), None)
        if found is not None:
            result[target] = df[found]
    if "review_text" not in result:
        raise ValueError("A review text column is required (review_text, review, text, comment, or feedback).")
    return result

def validate_and_clean(df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_columns(df)
    df["review_text"] = df["review_text"].fillna("").astype(str).str.strip()
    df = df[df["review_text"] != ""].drop_duplicates(subset=["review_text"])
    if df.empty:
        raise ValueError("The dataset contains no usable review text.")
    for col in ("product", "category"):
        if col not in df:
            df[col] = "Unknown"
        else:
            df[col] = df[col].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")
    if "rating" not in df:
        df["rating"] = pd.NA
    else:
        df["rating"] = pd.to_numeric(df["rating"], errors="coerce").clip(1, 5)
    if "date" not in df:
        df["date"] = pd.NaT
    else:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.reset_index(drop=True)
    df["review_id"] = df.index.astype(str)
    return df

def load_csv(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError("The uploaded CSV is empty.")
    return validate_and_clean(df)

def load_uploaded_csv(file) -> pd.DataFrame:
    df = pd.read_csv(file)
    if df.empty:
        raise ValueError("The uploaded CSV is empty.")
    return validate_and_clean(df)
