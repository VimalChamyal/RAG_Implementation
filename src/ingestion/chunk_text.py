def chunk_pages(pages, chunk_size=1500, overlap=250):

    if overlap >= chunk_size:
        raise ValueError("Overlap must be smaller than chunk size")

    chunks = []
    step = chunk_size - overlap

    for page in pages:
        text = page["text"]

        for start in range(0, len(text), step):
            chunk = text[start:start + chunk_size]

            if chunk.strip():
                chunks.append({
                    "text": chunk,
                    "page": page["page"],
                    "source": page["source"]
                })

    return chunks