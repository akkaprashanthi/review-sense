# Review Sense

Review Sense is an interview-ready, RAG-based customer feedback intelligence platform built with Streamlit. It indexes uploaded customer reviews, performs semantic retrieval with FAISS, and optionally uses an OpenAI-compatible LLM to produce evidence-grounded answers.

## Technology stack

- Python 3.12.10 (verified clean installation)
- Python 3.13.7 (previous development verification)
- Streamlit
- Pandas and NumPy
- Sentence Transformers: `all-MiniLM-L6-v2`
- FAISS `IndexFlatIP`
- LangChain / `langchain-openai`
- OpenAI-compatible model: `gpt-4o-mini` by default
- VADER sentiment analysis: `vaderSentiment`
- TF-IDF and `MiniBatchKMeans` complaint-theme clustering
- Plotly
- pytest

## Architecture

```mermaid
flowchart LR
  A[CSV Upload or Sample CSV] --> B[Validation and Text Cleaning]
  B --> C[Review Text Sentiment: VADER]
  B --> D[Sentence Embeddings]
  D --> E[Persisted FAISS Index]
  Q[Natural-Language Question] --> QE[Question Embedding]
  QE --> R[Similarity Search + Threshold]
  E --> R
  R --> P[Source-Grounded RAG Prompt]
  P --> L[OpenAI-Compatible LLM]
  R --> F[Supporting Reviews and Source IDs]
  L --> O[Grounded Answer]
  B --> T[TF-IDF + MiniBatch KMeans]
  T --> V[Complaint Theme Dashboard]
```

## RAG pipeline

1. CSV data is normalized and duplicated or empty reviews are removed.
2. `all-MiniLM-L6-v2` creates normalized 384-dimensional embeddings in batches.
3. FAISS stores embeddings and the original review metadata is persisted locally.
4. Questions use the same embedding model.
5. Cosine-style similarity is calculated with normalized inner-product search.
6. A larger candidate set is expanded to four times Top-K.
7. Candidates are reranked using a lightweight BM25-style lexical score combined with semantic similarity.
8. Results below the configurable similarity threshold are excluded.
9. The prompt includes review text, rating, product, category, and source ID.
10. With an API key, LangChain coordinates an OpenAI-compatible model.
11. The answer distinguishes facts from observations and cites source IDs.
12. Without an API key, the app returns a clearly labeled, source-supported retrieval-only summary.

## NLP sentiment

VADER analyzes the review text, not the rating. The compound score is:

- Positive at $\geq 0.05$
- Negative at $\leq -0.05$
- Neutral otherwise

Empty text is safely classified as Neutral. The dashboard compares these text classifications with rating-derived labels and reports their agreement rate.

## Complaint themes

Complaint discovery uses candidate negative or low-rating reviews with lightweight TF-IDF vectors and `MiniBatchKMeans`. It is practical for a laptop, has no additional model download, and does not require a GPU. Each cluster lists associated review counts and representative original reviews.

## Retrieval evaluation

The evaluation module calculates:

- Precision@K: relevant retrieved items among the top K retrieved items, divided by K.
- Recall@K: relevant retrieved items in the top K, divided by all relevant items.
- MRR: mean of $1/rank$ for the first relevant result for each query.

Relevance is defined manually in `data/evaluation_queries.json` as exact source IDs that directly discuss the question topic in the 1,200-review sample. It is not generated or inferred from model similarity. IDs are compared against `review_id` source IDs, not positional display numbers.

The representative evaluation set now contains six specific complaint queries rather than broad, underspecified questions. Every relevance judgment is an exact manually verified source ID. The same queries, labels and K=5 were used for both comparisons:

| Method | Precision@5 | Recall@5 | MRR |
|---|---:|---:|---:|
| FAISS baseline | 0.3000 | 0.3750 | 0.5000 |
| FAISS candidates + lightweight BM25 hybrid reranking | 0.3333 | 0.4167 | 0.5417 |

These results reflect the six-query synthetic evaluation set. The hybrid reranker improved precision, recall and MRR in this run. The small query count is insufficient for generalization. The Streamlit **Evaluation** page exposes every expected ID, retrieved ID and exact match.

Generation grounding can be evaluated with `answer_grounding()`. It is a lexical evidence check that reports an evidence overlap proxy and potentially unsupported words; it is not a substitute for human or model-based factuality evaluation.

## Windows setup

```powershell
cd "C:\path\to\reviewsense"
py -3.12 -m venv .venv312
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv312\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Copy the environment template:

```powershell
Copy-Item .env.example .env
```

Configure:

- `OPENAI_API_KEY`
- `OPENAI_BASE_URL=https://api.openai.com/v1`
- `LLM_MODEL=gpt-4o-mini`
- `EMBEDDING_MODEL=all-MiniLM-L6-v2`
- `TOP_K=5`

## Run

```powershell
cd "C:\path\to\reviewsense"
.\.venv312\Scripts\python.exe -m streamlit run app.py
```

Open `http://localhost:8501`.

## Tests

```powershell
.\.venv312\Scripts\python.exe -m pytest -q
```

Tests cover CSV validation, preprocessing, empty datasets, sentiment, theme grouping, FAISS retrieval, similarity thresholds, prompts, grounding, insufficient evidence, and evaluation metrics.

## Dataset uploads

Upload a CSV in the **Upload Dataset** page. Accepted review columns include `review_text`, `review`, `text`, `body`, `comment`, `feedback`, or `customer_review`. Product, rating, date, and category columns are optional or normalized.

## Retrieval-only mode

No API key is required for retrieval, supporting evidence, sentiment, analytics, and themes. If no key is configured, answers are explicitly labeled retrieval-only and summarize positive, neutral, and negative examples from evidence passing the threshold.

## Known limitations

- VADER is lexicon-based and may miss sarcasm or domain-specific language.
- TF-IDF clusters are simple and cluster quality varies on very small datasets.
- Retrieval similarity is not guaranteed to represent factual relevance.
- The lexical grounding check does not perform true semantic entailment.
- Generation quality depends on the configured external model.
- No API key or external generation was verified in this environment.

## Screenshots

Place actual application captures in `screenshots/` for:

- Dashboard overview
- Sentiment and rating comparison
- Complaint-theme analytics
- Review Explorer filters
- RAG answer and supporting evidence
- Retrieval Evaluation page

Screenshots are not committed until they are actually captured from the running application.

## AI usage disclosure

AI-generated answers use only the retrieved customer reviews in the supplied prompt. The application does not claim that a user’s data is sent to an external provider unless an OpenAI-compatible API key is configured. With no key, all analysis remains local except for the already-cached local embedding model.
