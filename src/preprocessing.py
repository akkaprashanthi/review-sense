import re
import pandas as pd

NEGATIONS = {"not", "no", "never", "didn't", "doesn't", "won't", "cannot", "can't"}

def clean_review(text: str) -> str:
    if text is None or pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^\w\s'!-]", " ", text)
    text = re.sub(r"!{2,}", "!", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def preprocess_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    result["clean_text"] = result["review_text"].apply(clean_review)
    result = result[result["clean_text"] != ""].reset_index(drop=True)
    return result
