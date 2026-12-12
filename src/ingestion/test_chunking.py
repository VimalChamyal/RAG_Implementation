
from src.ingestion.load_pdf import load_pdf
from src.ingestion.chunk_text import chunk_pages

pages = load_pdf("data/raw/sample.pdf")

chunks = chunk_pages(
    pages,
    chunk_size=1000,
    overlap=200
)

print("Total pages:", len(pages))
print("Total chunks:", len(chunks))

print("\nFirst chunk:\n")
print(chunks[0]["text"])

print("\nFirst chunk metadata:")
print({
    "page": chunks[0]["page"],
    "source": chunks[0]["source"]
})