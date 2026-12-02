import streamlit as st
import pandas as pd
import plotly.express as px

from src.config import SAMPLE_DATA, VECTOR_DIR, EMBEDDING_MODEL, TOP_K, OPENAI_API_KEY
from src.data_loader import load_csv, load_uploaded_csv
from src.preprocessing import preprocess_dataframe
from src.embeddings import generate_embeddings
from src.vector_store import build_or_load_index, dataset_fingerprint
from src.retriever import ReviewRetriever
from src.rag_pipeline import RAGPipeline
from src.analytics import rating_statistics, product_statistics
from src.sentiment import add_text_sentiment, sentiment_statistics, compare_rating_and_text_sentiment
from src.themes import discover_complaint_themes
from src.evaluation_inspector import inspect_retrieval

st.set_page_config(page_title="Review Sense", page_icon="RS", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
[data-testid="stAppViewContainer"] {background:#f6f8fb;} [section][data-testid="stSidebar"] {background:#10233f;}
[data-testid="stSidebar"] * {color:#fff;} .metric-card{background:white;border-radius:14px;padding:18px;border:1px solid #e7edf5;box-shadow:0 4px16px rgba(20,40,70,.05)}
.review-card{background:white;border-radius:12px;padding:16px;margin:8px 0;border-left:4px solid #4263eb}
h1,h2,h3{color:#16263b!important}.stButton>button{border-radius:8px;background:#4263eb;color:white;border:none;font-weight:600}</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## Review Sense")
    st.caption("Customer Feedback Intelligence")
    page = st.radio("Navigation", ["Dashboard", "Ask AI", "Review Explorer", "Analytics", "Evaluation", "Upload Dataset"], label_visibility="collapsed")
    st.divider()
    st.caption("Dataset status")

@st.cache_data(ttl=300)
def load_default():
    return add_text_sentiment(preprocess_dataframe(load_csv(SAMPLE_DATA)))

if "df" not in st.session_state:
    st.session_state.df = load_default()

df = st.session_state.df

@st.cache_resource(show_spinner=False)
def build_pipeline(text_hash: str, row_count: int):
    embeddings = generate_embeddings(df["clean_text"].tolist(), EMBEDDING_MODEL)
    index, metadata = build_or_load_index(df, embeddings, VECTOR_DIR, EMBEDDING_MODEL)
    return ReviewRetriever(index, metadata, EMBEDDING_MODEL)

try:
    retriever = build_pipeline(dataset_fingerprint(df), len(df))
except Exception as exc:
    st.sidebar.error(f"Index error: {exc}")
    retriever = None

stats = rating_statistics(df)
with st.sidebar:
    st.write(f"{stats['total']:,} reviews loaded")
    st.write(f"Average rating: {stats['average']:.2f} / 5")

if page == "Dashboard":
    st.title("Welcome to Review Sense")
    st.caption("Turn customer feedback into clear, evidence-backed decisions")
    c1,c2,c3,c4 = st.columns(4)
    cards=[("Total reviews",f"{stats['total']:,}"),("Average rating",f"{stats['average']:.2f}"),("Positive",f"{stats['positive']:,}"),("Negative",f"{stats['negative']:,}")]
    for col,(label,value) in zip([c1,c2,c3,c4],cards):
        col.markdown(f'<div class="metric-card"><small>{label}</small><h2>{value}</h2></div>',unsafe_allow_html=True)

    left,right = st.columns([1,1])
    with left:
        dist=pd.DataFrame({"Rating":[str(k) for k in stats['rating_counts']],"Reviews":list(stats['rating_counts'].values())})
        fig=px.bar(dist,x="Rating",y="Reviews",title="Rating distribution",color="Rating",color_discrete_sequence=["#4263eb"])
        fig.update_layout(showlegend=False,plot_bgcolor="white")
        st.plotly_chart(fig,use_container_width=True)
    with right:
        text_sentiment = sentiment_statistics(df)
        sentiment=pd.DataFrame({"Sentiment":["Positive","Neutral","Negative"],"Reviews":[text_sentiment['Positive'],text_sentiment['Neutral'],text_sentiment['Negative']]})
        fig=px.pie(sentiment,names="Sentiment",values="Reviews",title="NLP text sentiment",hole=.55,color_discrete_map={"Positive":"#20a779","Neutral":"#f0ad4e","Negative":"#dc5a5a"})
        st.plotly_chart(fig,use_container_width=True)

    st.subheader("Recent customer reviews")
    recent=df.copy()
    if "date" in recent:
        recent=recent.sort_values("date",ascending=False,na_position="last")
    for _,row in recent.head(5).iterrows():
        st.markdown(f'<div class="review-card"><b>{row["product"]}</b> &nbsp; ⭐ {row["rating"] if pd.notna(row["rating"]) else "N/A"}<br>{row["review_text"]}</div>',unsafe_allow_html=True)

    st.subheader("Quick questions")
    questions=["What are the most common customer complaints?","What do customers think about product quality?","What improvements should the company prioritize?","What do customers appreciate most?"]
    qcols=st.columns(2)
    for i,q in enumerate(questions):
        if qcols[i%2].button(q,key=f"quick{i}"):
            st.session_state.ask_question=q
            st.rerun()

    comparison=compare_rating_and_text_sentiment(df)
    st.caption(f"Rating/text sentiment agreement: {comparison['agreement_rate']:.1%}")

elif page == "Ask AI":
    st.title("Ask AI")
    st.caption("Ask questions across all uploaded customer feedback")
    if not OPENAI_API_KEY:
        st.info("Retrieval-only mode is active. Set OPENAI_API_KEY in `.env` to enable LLM-generated answers.")
    question=st.text_input("Ask about your customer feedback",value=st.session_state.get("ask_question",""),placeholder="What are the recurring delivery issues?")
    ctop,cthreshold=st.columns(2)
    top_k=ctop.slider("Supporting reviews",3,15,TOP_K)
    similarity_threshold=cthreshold.slider("Minimum similarity",0.0,1.0,0.35,0.05)
    if st.button("Analyze feedback",type="primary"):
        if not question.strip():
            st.warning("Please enter a natural-language question.")
        elif retriever is None:
            st.error("The retrieval index is unavailable.")
        else:
            with st.spinner("Searching reviews and preparing evidence..."):
                try:
                    reviews=retriever.retrieve(question,top_k,similarity_threshold)
                    answer=RAGPipeline().generate(question,reviews)
                except Exception as exc:
                    st.error(f"Could not complete the request: {exc}")
                else:
                    st.subheader("Answer")
                    st.markdown(answer)
                    st.subheader("Supporting reviews")
                    if not reviews:
                        st.warning("No relevant reviews were retrieved.")
                    for i,r in enumerate(reviews,1):
                        score=r.get("relevance_score",0)
                        source_id=r.get("source_id",r.get("review_id",i))
                        st.markdown(f'<div class="review-card"><b>Source {source_id}</b> &nbsp; Score: {score:.3f} &nbsp; | &nbsp; {r.get("product","Unknown")} &nbsp; | &nbsp; ⭐ {r.get("rating","N/A")}<br>{r.get("review_text","")}</div>',unsafe_allow_html=True)

elif page == "Review Explorer":
    st.title("Review Explorer")
    search=st.text_input("Search review text")
    c1,c2,c3=st.columns(3)
    products=["All"]+sorted(df["product"].dropna().astype(str).unique().tolist())
    product=c1.selectbox("Product",products)
    rating=c2.selectbox("Rating",["All",5,4,3,2,1])
    category=c3.selectbox("Category",["All"]+sorted(df["category"].dropna().astype(str).unique().tolist()))
    filtered=df.copy()
    if search:
        filtered=filtered[filtered["review_text"].str.contains(search,case=False,na=False)]
    if product != "All": filtered=filtered[filtered["product"]==product]
    if rating != "All": filtered=filtered[pd.to_numeric(filtered["rating"],errors="coerce")==rating]
    if category != "All": filtered=filtered[filtered["category"]==category]
    st.caption(f"Showing {len(filtered):,} reviews")
    st.dataframe(filtered[["review_text","product","rating","date","category"]].rename(columns={"review_text":"Review","product":"Product","rating":"Rating","date":"Date","category":"Category"}),use_container_width=True,height=520)

elif page == "Analytics":
    st.title("Customer Feedback Analytics")
    st.caption("Text sentiment uses VADER NLP. Complaint themes use TF-IDF and MiniBatch K-Means clustering.")
    c1,c2=st.columns(2)
    with c1:
        themes=discover_complaint_themes(df)
        complaint_df=pd.DataFrame({"Theme":list(themes["counts"].keys()),"Reviews":list(themes["counts"].values())})
        if not complaint_df.empty:
            fig=px.bar(complaint_df,x="Reviews",y="Theme",orientation="h",title="Discovered complaint themes")
            fig.update_layout(yaxis={"categoryorder":"total ascending"})
            st.plotly_chart(fig,use_container_width=True)
        else:
            st.info(themes["summary"])
        for cluster in themes["clusters"]:
            with st.expander(f"{cluster['name']} — {cluster['count']} reviews"):
                for review in cluster["representative_reviews"]:
                    st.write("• " + review)
    with c2:
        ps=product_statistics(df)
        fig=px.bar(ps,x="product",y="average_rating",title="Average rating by product",text_auto=".2f")
        fig.update_layout(xaxis_tickangle=-35)
        st.plotly_chart(fig,use_container_width=True)
    st.subheader("Product-wise review statistics")
    st.dataframe(product_statistics(df),use_container_width=True)

elif page == "Evaluation":
    st.title("Retrieval Evaluation")
    st.caption("Transparent comparison using the manually judged evaluation dataset. A source match is a direct source-ID match, not a similarity estimate.")
    if retriever is None:
        st.error("The retrieval index is unavailable.")
    else:
        with st.spinner("Running baseline and hybrid retrieval inspections..."):
            inspection = inspect_retrieval(retriever.index, retriever.metadata, EMBEDDING_MODEL, "data/evaluation_queries.json", k=5)

        baseline = inspection["baseline"]
        hybrid = inspection["hybrid"]
        c1, c2 = st.columns(2)
        c1.metric("FAISS Precision@5", f"{baseline['precision_at_k']:.4f}")
        c1.metric("FAISS Recall@5", f"{baseline['recall_at_k']:.4f}")
        c1.metric("FAISS MRR", f"{baseline['mrr']:.4f}")
        c2.metric("Hybrid Precision@5", f"{hybrid['precision_at_k']:.4f}")
        c2.metric("Hybrid Recall@5", f"{hybrid['recall_at_k']:.4f}")
        c2.metric("Hybrid MRR", f"{hybrid['mrr']:.4f}")

        st.subheader("Query-by-query inspection")
        for row in inspection["rows"]:
            with st.expander(row["question"]):
                st.write("Expected relevant IDs:", ", ".join(row["expected_ids"]))
                st.write("FAISS IDs:", ", ".join(row["baseline_ids"]) or "No results")
                st.write("FAISS matches:", ", ".join(row["baseline_matches"]) or "None")
                st.write("Hybrid IDs:", ", ".join(row["hybrid_ids"]) or "No results")
                st.write("Hybrid matches:", ", ".join(row["hybrid_matches"]) or "None")
                st.caption(f"FAISS P@5={row['baseline_precision']:.2f}, R@5={row['baseline_recall']:.2f}, RR={row['baseline_mrr']:.2f} | Hybrid P@5={row['hybrid_precision']:.2f}, R@5={row['hybrid_recall']:.2f}, RR={row['hybrid_mrr']:.2f}")

elif page == "Upload Dataset":
    st.title("Upload Dataset")
    st.caption("CSV columns accepted: review_text/review/text/comment/feedback, product_name/product, rating, date, category")
    uploaded=st.file_uploader("Choose a CSV file",type=["csv"])
    if uploaded:
        try:
            uploaded.seek(0)
            new_df=add_text_sentiment(preprocess_dataframe(load_uploaded_csv(uploaded)))
            st.session_state.df=new_df
            st.success(f"Successfully loaded {len(new_df):,} valid, duplicate-free reviews.")
            st.dataframe(new_df.head(20),use_container_width=True)
        except Exception as exc:
            st.error(f"Could not load dataset: {exc}")
