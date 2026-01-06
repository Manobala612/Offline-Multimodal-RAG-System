from embeddings.embedder import Embedder
from vectordb.vector_store import VectorStore


class Retriever:
    def __init__(self, embedder: Embedder, vector_store: VectorStore):
        self.embedder = embedder
        self.vector_store = vector_store

    def retrieve(self, query: str, top_k: int = 3):
        """
        Retrieve relevant text chunks for a user query.
        """
        query_embedding = self.embedder.embed_texts([query])
        results = self.vector_store.search(query_embedding, top_k)
        return results
