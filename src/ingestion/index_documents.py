
from src.ingestion.load_pdf import load_pdf
from src.ingestion.chunk_text import chunk_pages
from src.ingestion.embed import generate_embeddings

from src.retrieval.vector_store import (
    create_collection,
    store_chunks,
    verify_collection
)


def index_documents():

    # STEP 1: Load PDF
    print("\n1. Loading PDF...")

    pages = load_pdf("data/raw/sample.pdf")

    print(f"Extracted {len(pages)} pages.")

    # STEP 2: Chunk document
    print("\n2. Splitting document into chunks...")

    chunks = chunk_pages(
        pages,
        chunk_size=1000,
        overlap=200
    )

    print(f"Created {len(chunks)} chunks.")

    # STEP 3: Generate embeddings
    print("\n3. Generating embeddings...")

    texts = [chunk["text"] for chunk in chunks]

    embeddings = generate_embeddings(texts)

    print("Embedding matrix:", embeddings.shape)

    # STEP 4: Create Qdrant collection
    print("\n4. Creating Qdrant collection...")

    create_collection()

    # STEP 5: Store vectors
    print("\n5. Storing vectors...")

    store_chunks(chunks, embeddings)

    # STEP 6: Verify
    print("\n6. Verifying database...")

    verify_collection()

    print("\nDOCUMENT INDEXING COMPLETED!")


if __name__ == "__main__":
    index_documents()
