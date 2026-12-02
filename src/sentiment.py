from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import pandas as pd

_analyzer = SentimentIntensityAnalyzer()

def classify_sentiment(text: str):
    if text is None or pd.isna(text) or not str(text).strip():
        return {"label": "Neutral", "score": 0.0}
    score = _analyzer.polarity_scores(str(text))["compound"]
    if score >= 0.05:
        label = "Positive"
    elif score <= -0.05:
        label = "Negative"
    else:
        label = "Neutral"
    return {"label": label, "score": round(score, 4)}

def add_text_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    classifications = result["review_text"].apply(classify_sentiment)
    result["text_sentiment"] = classifications.apply(lambda x: x["label"])
    result["sentiment_score"] = classifications.apply(lambda x: x["score"])
    return result

def sentiment_statistics(df: pd.DataFrame):
    if "text_sentiment" not in df:
        df = add_text_sentiment(df)
    counts = df["text_sentiment"].value_counts()
    return {label: int(counts.get(label, 0)) for label in ("Positive", "Neutral", "Negative")}

def compare_rating_and_text_sentiment(df: pd.DataFrame):
    result = df.copy()
    if "text_sentiment" not in result:
        result = add_text_sentiment(result)
    ratings = pd.to_numeric(result["rating"], errors="coerce")
    result["rating_sentiment"] = ratings.map(lambda r: "Positive" if r >= 4 else ("Negative" if r <= 2 else "Neutral"))
    valid_ratings = ratings.notna()
    agreement = valid_ratings & (result["rating_sentiment"] == result["text_sentiment"])
    return {
        "agreement_rate": round(float(agreement[valid_ratings].sum() / valid_ratings.sum()), 4) if valid_ratings.any() else 0.0,
        "cross_tab": pd.crosstab(result["rating_sentiment"], result["text_sentiment"]).to_dict(),
    }
