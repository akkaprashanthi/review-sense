# Review Sense — 5–7 Minute Interview Demonstration

## 1. Launch (30 seconds)

```powershell
cd "C:\path\to\reviewsense"
.\.venv312\Scripts\python.exe -m streamlit run app.py
```

Open `http://localhost:8501`. Mention that the 1,200-review sample loads automatically and that no API key is needed for the local demo.

## 2. Dashboard (60 seconds)

Open **Dashboard**.

Explain:
- Total reviews, average rating, positive and negative counts are direct dataset statistics.
- The rating chart is based on customer ratings.
- The NLP chart uses VADER review-text analysis.
- The agreement metric compares text sentiment and rating sentiment, so disagreement is visible rather than hidden.
- Recent reviews are original customer feedback.

## 3. Review and dataset upload (60 seconds)

Open **Review Explorer** and demonstrate:
- Search terms
- Product filtering
- Rating filtering
- Category filtering

Open **Upload Dataset** and show that a CSV with a recognized review column can be loaded. Explain validation, missing text handling and duplicate removal.

## 4. Sentiment and themes (75 seconds)

Open **Analytics**.

Explain:
- VADER returns Positive, Neutral or Negative for review text.
- Rating and text sentiment are separate signals.
- Complaint themes use TF-IDF and MiniBatch K-Means.
- Theme names are generated from representative terms and are an exploratory clustering aid, not a guaranteed semantic taxonomy.
- Expand representative-review examples.

## 5. RAG retrieval-only demonstration (90 seconds)

Open **Ask AI**.

Ask:
- “Which reviews say an item arrived late?”
- “What do customers say about poor product quality?”
- “Which reviews report unresponsive customer service?”

Explain:
- The question and review text use the same Sentence Transformer model.
- FAISS returns semantic candidates.
- The lightweight BM25 reranker combines lexical overlap with semantic similarity.
- The similarity threshold removes weak evidence.
- Source IDs and supporting original reviews are displayed.
- Retrieval-only mode is active when no API key is configured.

## 6. Evaluation page (60–75 seconds)

Open **Evaluation**.

Explain:
- Relevance judgments are manually documented in `data/evaluation_queries.json`.
- Precision@5, Recall@5 and MRR measure retrieval quality, not answer generation quality.
- The page shows expected IDs, baseline IDs, hybrid IDs and exact matches.
- The improved, specific evaluation questions and actual aggregate metrics are shown.
- Do not describe exact matches as proof of answer faithfulness.

## 7. Close (30 seconds)

Summarize:
- All core local analysis is lightweight and uses existing dependencies.
- External answer generation is optional and clearly disclosed.
- Remaining limitations include synthetic evaluation data, lexicon sentiment, clustering instability on small datasets and non-production-scale retrieval.

## Interview prompts

Be ready to explain:
- Why cosine similarity is implemented using normalized inner-product FAISS search.
- Why source IDs are necessary for evidence verification.
- Why a zero or modest retrieval metric is more defensible than inflated scores.
- Why VADER sentiment and rating sentiment should not be conflated.
- Why lexical grounding is not proof of factual entailment.
