
from pathlib import Path
from qdrant_client import QdrantClient, models

COLLECTION_NAME = "rag_documents"
VECTOR_SIZE = 384

# Persistent local vector database
DB_PATH = Path("data/qdrant_db")
DB_PATH.mkdir(parents=True, exist_ok=True)

client = QdrantClient(path=str(DB_PATH))


def create_collection():

    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=VECTOR_SIZE,
            distance=models.Distance.COSINE
        )
    )

    print(f"Collection '{COLLECTION_NAME}' created.")


def store_chunks(chunks, embeddings):

    if len(chunks) != len(embeddings):
        raise ValueError("Number of chunks and embeddings do not match.")

    points = []

    for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):

        points.append(
            models.PointStruct(
                id=i,
                vector=embedding.tolist(),
                payload={
                    "text": chunk["text"],
                    "page": chunk["page"],
                    "source": chunk["source"]
                }
            )
        )

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
        wait=True
    )

    print(f"Stored {len(points)} chunks in Qdrant.")


def verify_collection():

    info = client.get_collection(COLLECTION_NAME)

    print("\n----- QDRANT VERIFICATION -----")
    print("Collection:", COLLECTION_NAME)
    print("Stored vectors:", info.points_count)
    print("Vector dimension:", VECTOR_SIZE)
    print("--------------------------------")


if __name__ == "__main__":

    create_collection()
    verify_collection()
