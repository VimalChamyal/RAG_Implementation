
import os
from dotenv import load_dotenv
from google import genai

from src.retrieval.search import retrieve_chunks
from src.retrieval.reranker import rerank_chunks

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)


def generate_answer(question):

    print("\n1. Retrieving candidate chunks...")

    candidates = retrieve_chunks(
        question,
        top_k=10
    )

    print(f"Retrieved {len(candidates)} chunks.")

    print("\n2. Reranking candidates...")

    chunks = rerank_chunks(
        question,
        candidates,
        top_k=5
    )

    print("\nSelected chunks:")

    for chunk in chunks:
        print(
            f"Page {chunk['page']} | "
            f"Rerank score: {chunk['rerank_score']:.4f}"
        )

    print("\n3. Preparing context...")

    context = ""

    for chunk in chunks:
        context += (
            f"\n[Page {chunk['page']}]\n"
            f"{chunk['text']}\n"
        )

    prompt = f"""
You are a question-answering assistant for the book
Wings of Fire by A.P.J. Abdul Kalam.

Answer using ONLY the supplied context.

Rules:
1. Do not invent facts.
2. If the context lacks the answer, say so.
3. Explain clearly.
4. Cite relevant page numbers.
5. Distinguish facts from interpretation.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    print("\n4. Generating answer with Gemini...")

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text


if __name__ == "__main__":

    question = input("\nAsk a question about Wings of Fire: ")

    answer = generate_answer(question)

    print("\n===== RERANKED RAG ANSWER =====\n")
    print(answer)
