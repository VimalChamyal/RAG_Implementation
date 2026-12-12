
from sentence_transformers import CrossEncoder

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

print("Loading cross-encoder model...")

reranker = CrossEncoder(
    MODEL_NAME,
    device="cpu"
)


def rerank_chunks(query, chunks, top_k=5):

    if not chunks:
        return []

    # Create question-chunk pairs
    pairs = [
        [query, chunk["text"]]
        for chunk in chunks
    ]

    # Calculate relevance scores
    scores = reranker.predict(pairs)

    # Attach scores to chunks
    for chunk, score in zip(chunks, scores):
        chunk["rerank_score"] = float(score)

    # Sort by relevance score (highest first)
    reranked_chunks = sorted(
        chunks,
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    return reranked_chunks[:top_k]


if __name__ == "__main__":

    from src.retrieval.search import retrieve_chunks

    question = input("Ask a question: ")

    # Retrieve initial candidates from Qdrant
    candidates = retrieve_chunks(question, top_k=10)

    # Rerank candidates
    results = rerank_chunks(
        question,
        candidates,
        top_k=5
    )

    print("\n===== RERANKED RESULTS =====")

    for rank, result in enumerate(results, start=1):
        print(f"\nRank: {rank}")
        print(f"Page: {result['page']}")
        print(f"Original score: {result['score']:.4f}")
        print(f"Rerank score: {result['rerank_score']:.4f}")
        print(result["text"][:400])
