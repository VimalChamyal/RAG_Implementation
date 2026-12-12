
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION_NAME = "rag_documents"
DB_PATH = "data/qdrant_db"

# Load embedding model once
model = SentenceTransformer(MODEL_NAME, device="cpu")


def retrieve_chunks(query, top_k=10):

    # Convert query into a 384-dimensional embedding
    query_vector = model.encode(
        query,
        normalize_embeddings=True
    ).tolist()

    # Open and close Qdrant connection safely
    client = QdrantClient(path=DB_PATH)

    try:
        results = client.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vector,
            limit=top_k
        ).points

        return [
            {
                "text": result.payload["text"],
                "page": result.payload["page"],
                "source": result.payload["source"],
                "score": result.score
            }
            for result in results
        ]

    finally:
        client.close()


if __name__ == "__main__":

    question = input("Ask a question: ")

    results = retrieve_chunks(question, top_k=10)

    for i, result in enumerate(results, start=1):
        print(f"\n--- Result {i} ---")
        print(f"Page: {result['page']}")
        print(f"Score: {result['score']:.4f}")
        print(result["text"][:500])
