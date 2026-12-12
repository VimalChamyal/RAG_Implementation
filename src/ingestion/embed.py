
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

print("Loading local embedding model...")

model = SentenceTransformer(
    MODEL_NAME,
    device="cpu"
)


def generate_embeddings(texts, batch_size=16):

    print(f"Generating embeddings for {len(texts)} chunks...")

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    print("Embedding generation completed.")
    print("Embedding shape:", embeddings.shape)

    return embeddings


if __name__ == "__main__":

    sample_texts = [
        "Solar energy converts sunlight into electricity.",
        "Photovoltaic panels generate electrical power.",
        "The Indian cricket team won the match."
    ]

    vectors = generate_embeddings(sample_texts)

    print("Embedding shape:", vectors.shape)
    print("Solar vs Photovoltaic:", np.dot(vectors[0], vectors[1]))
    print("Solar vs Cricket:", np.dot(vectors[0], vectors[2]))
