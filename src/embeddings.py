from functools import lru_cache
from sentence_transformers import SentenceTransformer

@lru_cache(maxsize=2)
def get_embedding_model(model_name: str):
    return SentenceTransformer(model_name)

def generate_embeddings(texts, model_name: str, batch_size: int = 64):
    model = get_embedding_model(model_name)
    return model.encode(list(texts), batch_size=batch_size, show_progress_bar=False, convert_to_numpy=True)
