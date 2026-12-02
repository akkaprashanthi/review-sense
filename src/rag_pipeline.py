from typing import List, Dict
from src.config import OPENAI_API_KEY, OPENAI_BASE_URL, LLM_MODEL

SYSTEM_PROMPT = """You are a customer feedback analyst. Answer only from the retrieved reviews below.
Do not invent feedback or use outside knowledge. Separate recurring positive and negative patterns when relevant.
Distinguish each section as FACTS (directly stated in reviews) or OBSERVATIONS (limited inference from repeated patterns).
If evidence is insufficient or the review IDs are unrelated, say: 'Insufficient evidence to answer confidently.'
Cite every claim with source IDs as [Source: 12]. Keep the answer concise and evidence-grounded.
Do not recommend priorities unless at least three supporting reviews substantiate the pattern."""

def build_rag_prompt(question: str, reviews: List[Dict]) -> str:
    evidence = "\n\n".join(
        f"[Source: {r.get('source_id', r.get('review_id', i))}] Product: {r.get('product','Unknown')} | Rating: {r.get('rating','N/A')} | Category: {r.get('category','Unknown')}\n{r.get('review_text','')}"
        for i, r in enumerate(reviews, 1)
    )
    if not evidence:
        evidence = "No reviews were retrieved."
    return f"{SYSTEM_PROMPT}\n\nQuestion: {question}\n\nRetrieved customer reviews:\n{evidence}"

def retrieval_only_answer(reviews: List[Dict]) -> str:
    if not reviews:
        return "Insufficient evidence to answer confidently. No reviews passed the similarity threshold."
    positive = [r for r in reviews if pd_rating(r) >= 4]
    negative = [r for r in reviews if pd_rating(r) <= 2]
    neutral = [r for r in reviews if 2 < pd_rating(r) < 4]
    parts = ["Retrieval-only summary (LLM API key is not configured):"]
    parts.append(f"Retrieved {len(reviews)} relevant reviews: {len(positive)} positive, {len(neutral)} neutral, and {len(negative)} negative by rating.")
    if positive:
        parts.append("Positive feedback examples: " + "; ".join(r["review_text"][:140] for r in positive[:2]))
    if negative:
        parts.append("Negative feedback examples: " + "; ".join(r["review_text"][:140] for r in negative[:2]))
    parts.append("Configure OPENAI_API_KEY for an evidence-grounded LLM-generated summary.")
    return "\n".join(parts)

def pd_rating(review):
    try:
        return float(review.get("rating"))
    except (TypeError, ValueError):
        return 3.0

class RAGPipeline:
    def generate(self, question: str, reviews: List[Dict]) -> str:
        if not reviews:
            return "Insufficient evidence to answer confidently. No reviews passed the similarity threshold."
        if not OPENAI_API_KEY:
            return retrieval_only_answer(reviews)
        try:
            from langchain_openai import ChatOpenAI
            llm = ChatOpenAI(model=LLM_MODEL, api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL, temperature=0)
            prompt = build_rag_prompt(question, reviews)
            response = llm.invoke(prompt)
            return response.content
        except Exception as exc:
            return f"The LLM could not generate an answer: {exc}\n\n" + retrieval_only_answer(reviews)
