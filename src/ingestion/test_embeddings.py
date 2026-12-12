
import os
import requests
import numpy as np
from dotenv import load_dotenv

from src.ingestion.load_pdf import load_pdf
from src.ingestion.chunk_text import chunk_pages

load_dotenv()

HF_TOKEN = os.getenv("HF_TOKEN")

MODEL = "sentence-transformers/all-MiniLM-L6-v2"

from huggingface_hub import InferenceClient

client = InferenceClient(
    provider="hf-inference",
    api_key=HF_TOKEN
)

pages = load_pdf("data/raw/sample.pdf")
chunks = chunk_pages(pages, chunk_size=1000, overlap=200)

texts = [chunk["text"] for chunk in chunks]

embeddings = client.feature_extraction(
    texts,
    model=MODEL
)

embeddings = np.array(embeddings)

print("Chunks:", len(chunks))
print("Embedding shape:", embeddings.shape)
print("First 10 values:", embeddings[0][:10])

# Normalize vectors for cosine similarity
norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
embeddings = embeddings / norms

similarity = np.dot(embeddings[0], embeddings[1])

print("Cosine similarity:", similarity)
