from typing import List, Dict, Any
from qdrant_client import QdrantClient, models
from fastembed import TextEmbedding, SparseTextEmbedding
from sentence_transformers import CrossEncoder

from src.vector_store import (
    COLLECTION_NAME,
    STORAGE_PATH,
    DENSE_MODEL_NAME,
    SPARSE_MODEL_NAME,
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
)

RERANKER_MODEL_NAME = "BAAI/bge-reranker-base"

class HybridRetriever:
    def __init__(
        self,
        storage_path: str = STORAGE_PATH,
        collection_name: str = COLLECTION_NAME,
        use_reranker: bool = True,
    ):
        self.collection_name = collection_name
        self.client = QdrantClient(path=storage_path)

        print(f"Loading dense model: {DENSE_MODEL_NAME}...")
        self.dense_model = TextEmbedding(model_name=DENSE_MODEL_NAME)

        print(f"Loading sparse BM25 model: {SPARSE_MODEL_NAME}...")
        self.sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL_NAME)

        self.reranker = None
        if use_reranker:
            print(f"Loading cross-encoder reranker: {RERANKER_MODEL_NAME}...")
            self.reranker = CrossEncoder(RERANKER_MODEL_NAME)


    def _format_results(self, points) -> List[Dict[str, Any]]:
        """Converts Qdrant scored points into clean dictionaries with metadata."""
        results = []
        for point in points:
            payload = point.payload or {}
            results.append(
                {
                    "id": point.id,
                    "text": payload.get("text", ""),
                    "source_file": payload.get("source_file", "unknown"),
                    "page_number": payload.get("page_number", 1),
                    "chunk_index": payload.get("chunk_index", -1),
                    "score": float(point.score),
                }
            )
        return results

    def search_dense(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Dense-only semantic search (useful as a baseline for Ragas evals)."""
        dense_vec = list(self.dense_model.embed([query]))[0].tolist()
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=dense_vec,
            using=DENSE_VECTOR_NAME,
            limit=top_k,
        )
        return self._format_results(response.points)

    def search_hybrid(
        self,
        query: str,
        top_k: int = 5,
        prefetch_k: int = 20,
        rerank: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Hybrid search combining Dense + BM25 via Reciprocal Rank Fusion (RRF),
        optionally followed by Cross-Encoder reranking.
        """
        dense_vec = list(self.dense_model.embed([query]))[0].tolist()
        sparse_vec = list(self.sparse_model.embed([query]))[0]

        fetch_limit = prefetch_k if (rerank and self.reranker) else top_k

        response = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_vec,
                    using=DENSE_VECTOR_NAME,
                    limit=prefetch_k,
                ),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse_vec.indices.tolist(),
                        values=sparse_vec.values.tolist(),
                    ),
                    using=SPARSE_VECTOR_NAME,
                    limit=prefetch_k,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=fetch_limit,
        )

        candidates = self._format_results(response.points)

        if rerank and self.reranker and candidates:
            return self._rerank(query, candidates, top_k=top_k)
        return candidates[:top_k]

    def _rerank(
        self, query: str, candidates: List[Dict[str, Any]], top_k: int = 5
    ) -> List[Dict[str, Any]]:
        """Re-scores candidate chunks using the Cross-Encoder model."""
        pairs = [(query, doc["text"]) for doc in candidates]
        scores = self.reranker.predict(pairs)

        for doc, score in zip(candidates, scores):
            doc["rerank_score"] = float(score)

        reranked = sorted(candidates, key=lambda x: x["rerank_score"], reverse=True)
        return reranked[:top_k]

    def close(self):
        self.client.close()

if __name__ == "__main__":
    retriever = HybridRetriever(use_reranker=True)
    test_query = "How does Chain-of-Thought prompting improve reasoning?"

    print(f"\nQuery: {test_query}\n")
    results = retriever.search_hybrid(test_query, top_k=3, rerank=True)

    for i, r in enumerate(results, 1):
        print(f"--- Rank {i} | {r['source_file']} (p. {r['page_number']}) ---")
        print(f"RRF score: {r['score']:.4f} | Rerank score: {r.get('rerank_score', 0):.4f}")
        print(f"{r['text'][:300]}...\n")

    retriever.close()