import pandas as pd
import numpy as np
import faiss

from src.data_loader import validate_and_clean
from src.preprocessing import clean_review, preprocess_dataframe
from src.vector_store import search
from src.rag_pipeline import build_rag_prompt, retrieval_only_answer
from src.analytics import rating_statistics


def test_csv_validation_and_duplicates():
    df=pd.DataFrame({"review":["Great product", "Great product", None, "Bad battery"],"product_name":["A","A","A","B"],"rating":[5,5,3,1]})
    cleaned=validate_and_clean(df)
    assert len(cleaned)==2
    assert {"review_text","product","rating"}.issubset(cleaned.columns)


def test_empty_dataset():
    try:
        validate_and_clean(pd.DataFrame({"review":[None, "  "]}))
    except ValueError as exc:
        assert "no usable" in str(exc).lower()
    else:
        raise AssertionError("Expected empty dataset error")


def test_preprocessing_preserves_negation():
    assert clean_review("Not good!!!") == "Not good!"
    df=pd.DataFrame({"review_text":["  Excellent  ",None],"product":["A","A"]})
    result=preprocess_dataframe(df)
    assert len(result)==1


def test_faiss_retrieval():
    vectors=np.array([[1,0],[0,1],[.8,.2]],dtype="float32")
    faiss.normalize_L2(vectors)
    index=faiss.IndexFlatIP(2)
    index.add(vectors)
    meta=pd.DataFrame({"review_text":["one","two","three"]})
    results=search(index,np.array([1,0],dtype="float32"),meta,2)
    assert len(results)==2
    assert results[0]["relevance_score"]>=results[1]["relevance_score"]


def test_prompt_uses_retrieved_evidence():
    prompt=build_rag_prompt("quality?",[{ "review_text":"Excellent build","product":"A","rating":5,"category":"Electronics"}])
    assert "Excellent build" in prompt
    assert "quality?" in prompt


def test_retrieval_only_fallback():
    answer=retrieval_only_answer([{"review_text":"Great","rating":5},{"review_text":"Bad","rating":1}])
    assert "Retrieval-only" in answer
    assert "2 relevant" in answer


def test_rating_statistics():
    stats=rating_statistics(pd.DataFrame({"rating":[1,3,5]}))
    assert stats["total"]==3
    assert stats["average"]==3
    assert stats["positive"]==1
    assert stats["neutral"]==1
    assert stats["negative"]==1


def test_nlp_sentiment():
    from src.sentiment import classify_sentiment
    assert classify_sentiment("Excellent product, highly recommended!")["label"] == "Positive"
    assert classify_sentiment("Terrible battery and broken parts")["label"] == "Negative"
    assert classify_sentiment("")["label"] == "Neutral"


def test_complaint_theme_grouping():
    from src.themes import discover_complaint_themes
    df=pd.DataFrame({"review_text":["Battery dies quickly","Battery drains fast","Item arrived late","Delivery was slow"],"rating":[1,2,1,2],"text_sentiment":["Negative"]*4})
    themes=discover_complaint_themes(df, max_themes=2)
    assert themes["clusters"]
    assert sum(c["count"] for c in themes["clusters"])==len(df)


def test_similarity_threshold():
    vectors=np.array([[1,0],[0,1]],dtype="float32")
    index=faiss.IndexFlatIP(2); index.add(vectors)
    meta=pd.DataFrame({"review_text":["exact","orthogonal"]})
    filtered=search(index,np.array([1,0],dtype="float32"),meta,2,similarity_threshold=0.99)
    assert len(filtered)==1


def test_insufficient_evidence():
    assert "Insufficient evidence" in retrieval_only_answer([])


def test_evaluation_metrics():
    from src.evaluation import precision_at_k, recall_at_k, reciprocal_rank
    retrieved=["a","b","c"]
    assert precision_at_k(["b","c"],retrieved,3)==2/3
    assert recall_at_k(["b","c"],retrieved,3)==1.0
    assert reciprocal_rank(["c"],retrieved)==1/3


def test_evaluation_edge_cases():
    from src.evaluation import precision_at_k, recall_at_k, reciprocal_rank
    assert precision_at_k([], ["a"], 5) == 0.0
    assert recall_at_k([], ["a"], 5) == 0.0
    assert reciprocal_rank(["missing"], []) == 0.0
    assert reciprocal_rank(["a"], ["a","a","b"]) == 1.0
    assert precision_at_k(["a"], ["a","x"], 5) == 0.5


def test_hybrid_retriever_smoke():
    from src.hybrid_retriever import hybrid_rank
    metadata=pd.DataFrame({"review_id":["0","1"],"review_text":["arrived late","great battery"]})
    candidates=[{"source_id":"0","relevance_score":0.4,"review_text":"arrived late"},{"source_id":"1","relevance_score":0.5,"review_text":"great battery"}]
    ranked=hybrid_rank("delivery arrived late",candidates,metadata)
    assert ranked[0]["source_id"]=="0"


def test_empty_theme_dataset():
    from src.themes import discover_complaint_themes
    assert discover_complaint_themes(pd.DataFrame())["clusters"] == []


def test_sentiment_edge_cases():
    from src.sentiment import classify_sentiment, compare_rating_and_text_sentiment
    assert classify_sentiment(None)["label"] == "Neutral"
    assert classify_sentiment("It was okay, but battery life could improve")["label"] in {"Positive","Neutral","Negative"}
    missing=pd.DataFrame({"review_text":["good"],"rating":[None]})
    assert compare_rating_and_text_sentiment(missing)["agreement_rate"] == 0.0


def test_grounding_metadata():
    from src.evaluation import answer_grounding
    result=answer_grounding("Battery excellent [Source 1]",[{ "review_text":"The battery is excellent"}])
    assert "faithfulness" in result


def test_search_empty_and_invalid_threshold():
    assert search(None,np.array([1.0]),pd.DataFrame(),5,0.35)==[]
    try:
        search(None,np.array([1.0]),pd.DataFrame({"review_text":["x"]}),5,1.5)
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid threshold should be rejected")


def test_evaluation_inspector_with_real_dataset(tmp_path):
    from src.data_loader import load_csv
    from src.preprocessing import preprocess_dataframe
    from src.embeddings import generate_embeddings
    from src.vector_store import build_or_load_index
    from src.evaluation_inspector import inspect_retrieval
    df=preprocess_dataframe(load_csv("data/sample_reviews.csv"))
    embeddings=generate_embeddings(df["clean_text"].tolist(),"all-MiniLM-L6-v2",batch_size=64)
    index,metadata=build_or_load_index(df,embeddings,tmp_path,"all-MiniLM-L6-v2")
    result=inspect_retrieval(index,metadata,"all-MiniLM-L6-v2","data/evaluation_queries.json",k=5)
    assert len(result["rows"])==6
    assert set(result["baseline"]) >= {"precision_at_k","recall_at_k","mrr","k"}
    assert set(result["hybrid"]) >= {"precision_at_k","recall_at_k","mrr","k"}
