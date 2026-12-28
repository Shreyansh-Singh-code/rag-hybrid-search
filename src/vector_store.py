from typing import List
from langchain_core.documents import Document
from qdrant_client import QdrantClient, models
from fastembed import TextEmbedding, SparseTextEmbedding


COLLECTION_NAME = "research_papers_hybrid"
STORAGE_PATH = "qdrant_storage"

DENSE_MODEL_NAME = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL_NAME = "Qdrant/bm25"

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "bm25"


class HybridVectorStore:
    def __init__(
        self,
        storage_path: str = STORAGE_PATH,
        collection_name: str = COLLECTION_NAME,
    ):
        self.collection_name = collection_name
        # Local persistent storage (no Docker needed!)
        self.client = QdrantClient(path=storage_path)

        print(f"Loading dense model: {DENSE_MODEL_NAME}...")
        self.dense_model = TextEmbedding(model_name=DENSE_MODEL_NAME)

        print(f"Loading sparse BM25 model: {SPARSE_MODEL_NAME}...")
        self.sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL_NAME)

        self._ensure_collection()

    def _ensure_collection(self):
        """Creates the Qdrant collection with both dense and sparse vector configs."""
        if self.client.collection_exists(self.collection_name):
            print(f"Collection '{self.collection_name}' already exists.")
            return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=384,  # bge-small-en-v1.5 output dimension
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: models.SparseVectorParams(
                    modifier=models.Modifier.IDF  # Enables true BM25 IDF weighting
                )
            },
        )
        print(f"Created hybrid collection: '{self.collection_name}'")




    def index_chunks(self, chunks: List[Document], batch_size: int = 64):
            """Embeds chunks into both dense & sparse vectors and upserts them into Qdrant."""
            if not chunks:
                print("No chunks to index.")
                return

            total = len(chunks)
            print(f"Indexing {total} chunks into Qdrant (batch_size={batch_size})...")

            for start in range(0, total, batch_size):
                batch = chunks[start : start + batch_size]
                texts = [doc.page_content for doc in batch]

                # Generate dense & sparse embeddings in parallel batches
                dense_embeddings = list(self.dense_model.embed(texts))
                sparse_embeddings = list(self.sparse_model.embed(texts))

                points = []
                for idx, (doc, dense_vec, sparse_vec) in enumerate(
                    zip(batch, dense_embeddings, sparse_embeddings)
                ):
                    point_id = start + idx
                    points.append(
                        models.PointStruct(
                            id=point_id,
                            vector={
                                DENSE_VECTOR_NAME: dense_vec.tolist(),
                                SPARSE_VECTOR_NAME: models.SparseVector(
                                    indices=sparse_vec.indices.tolist(),
                                    values=sparse_vec.values.tolist(),
                                ),
                            },
                            payload={
                                "text": doc.page_content,
                                **doc.metadata,
                            },
                        )
                    )

                self.client.upsert(
                    collection_name=self.collection_name,
                    points=points,
                )
                print(f"  Indexed {min(start + batch_size, total)}/{total} chunks")

            print("Indexing complete!")


if __name__ == "__main__":
    from src.ingestion import run_ingestion

    chunks = run_ingestion("data")
    store = HybridVectorStore()
    store.index_chunks(chunks)

    info = store.client.get_collection(COLLECTION_NAME)
    print(f"\nTotal points stored in Qdrant: {info.points_count}")
