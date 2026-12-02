from src.embeddings import generate_embeddings
from src.vector_store import search
from src.hybrid_retriever import hybrid_rank

class ReviewRetriever:
    def __init__(self, index, metadata, embedding_model):
        self.index = index
        self.metadata = metadata
        self.embedding_model = embedding_model

    def retrieve(self, question: str, top_k: int = 5, similarity_threshold: float = 0.35):
        if not question or not question.strip():
            raise ValueError("Enter a question to search customer reviews.")
        query_embedding = generate_embeddings([question], self.embedding_model)[0]
        candidate_count = max(top_k * 4, top_k)
        candidates = search(self.index, query_embedding, self.metadata, candidate_count, similarity_threshold)
        ranked = hybrid_rank(question, candidates, self.metadata)
        return ranked[:top_k]
