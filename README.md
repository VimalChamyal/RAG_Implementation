# End-to-End Retrieval-Augmented Generation (RAG) System

An end-to-end Retrieval-Augmented Generation (RAG) application that enables users to query PDF documents using semantic search, vector retrieval, cross-encoder reranking, and LLM-based answer generation.

## Overview

This project implements a modular RAG pipeline from scratch using Python.

It combines locally generated document embeddings, Qdrant vector search, cross-encoder reranking, and Google's Gemini API to generate context-grounded answers with source page references.

The objective is to explore and implement the core components of a RAG system without relying on high-level RAG frameworks such as LangChain.

## Architecture

```mermaid
flowchart TD
    A[PDF Document] --> B[PDF Extraction]
    B --> C[Text Chunking]
    C --> D[Sentence Transformer Embeddings]
    D --> E[Qdrant Vector Database]

    F[User Query] --> G[Query Embedding]
    G --> E

    E --> H[Top-K Candidate Retrieval]
    H --> I[Cross-Encoder Reranking]
    I --> J[Top Relevant Chunks]
    J --> K[Gemini LLM]
    K --> L[Grounded Answer with Page References]
```

## Technology Stack

| Component              | Technology             |
| ---------------------- | ---------------------- |
| Programming Language   | Python                 |
| PDF Processing         | PyPDF                  |
| Text Embeddings        | Sentence Transformers  |
| Embedding Model        | all-MiniLM-L6-v2       |
| Vector Database        | Qdrant                 |
| Retrieval              | Dense Vector Search    |
| Reranking              | Cross-Encoder          |
| Reranking Model        | ms-marco-MiniLM-L-6-v2 |
| LLM                    | Google Gemini          |
| Environment Management | uv                     |
| Version Control        | Git and GitHub         |

## Implemented Features

### 1. Document Ingestion

- Extracts text from PDF documents using PyPDF.
- Preserves source document and page-level metadata.

### 2. Text Chunking

- Splits extracted text into smaller overlapping chunks.
- Maintains source and page metadata for traceability.

### 3. Embedding Generation

- Uses Sentence Transformers to generate dense vector embeddings.
- Runs locally using the `all-MiniLM-L6-v2` model.
- Generates 384-dimensional embeddings.

### 4. Vector Storage and Retrieval

- Stores document embeddings in a local Qdrant database.
- Uses cosine similarity for semantic retrieval.
- Retrieves the top-K candidate chunks for a user query.

### 5. Cross-Encoder Reranking

- Applies a cross-encoder to evaluate query–document relevance.
- Reorders retrieved chunks based on relevance scores.
- Selects the highest-ranked chunks for answer generation.

### 6. LLM-Based Answer Generation

- Uses Google's Gemini API.
- Generates answers using retrieved document context.
- Instructs the model to avoid unsupported claims and cite source pages.

### 7. Retrieval Evaluation

- Implements an initial page-level retrieval evaluation module.
- Measures Hit@K, Recall@K, and Mean Reciprocal Rank (MRR).

## Initial Evaluation

The first evaluation experiment used a manually labelled question about the experimental SLV-3 launch described in the test document.

| Metric   | Top 3 | Top 5 | Top 10 |
| -------- | ----: | ----: | -----: |
| Hit@K    |  0.00 |  1.00 |   1.00 |
| Recall@K |  0.00 |  0.50 |   1.00 |
| MRR@K    |  0.00 |  0.20 |   0.20 |

**Observation:** Both manually identified relevant pages were retrieved within the top 10 results. However, the first relevant result appeared at rank 5, indicating scope for improving retrieval ranking.

These are preliminary results from a single test question, not a general performance benchmark.

## Project Structure

```text
RAG_Implementation/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── experiments/
│   └── evaluate_retrieval.py
│
├── src/
│   ├── ingestion/
│   │   ├── load_pdf.py
│   │   ├── chunk_text.py
│   │   ├── embed.py
│   │   ├── index_documents.py
│   │   ├── test_chunking.py
│   │   └── test_embeddings.py
│   │
│   ├── retrieval/
│   │   ├── vector_store.py
│   │   ├── search.py
│   │   └── reranker.py
│   │
│   └── generation/
│       └── answer.py
│
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Installation and Setup

### Prerequisites

- Python 3.12
- Git
- uv package manager
- Google Gemini API key

### 1. Clone the repository

```bash
git clone https://github.com/VimalChamyal/RAG_Implementation.git
cd RAG_Implementation
```

### 2. Install dependencies

```bash
uv sync
```

### 3. Configure environment variables

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Never commit your API key to GitHub.

### 4. Add a PDF document

Create the directory:

```text
data/raw/
```

Place your PDF document inside it and name it:

```text
sample.pdf
```

### 5. Index the document

```bash
uv run python -m src.ingestion.index_documents
```

This extracts the PDF text, creates chunks, generates embeddings, and stores vectors in Qdrant.

### 6. Run retrieval

```bash
uv run python -m src.retrieval.search
```

### 7. Run retrieval evaluation

```bash
uv run python -m experiments.evaluate_retrieval
```

### 8. Generate answers using RAG

```bash
uv run python -m src.generation.answer
```

The cross-encoder model is loaded during reranking. Initial model downloads may take some time.

## Scope for Future Improvements

The following enhancements are planned and are not yet implemented:

- [ ] Streamlit-based interactive web interface.
- [ ] Cloud deployment and public demo.
- [ ] Hybrid retrieval combining BM25 and dense vector search.
- [ ] Advanced chunking strategies.
- [ ] Retrieval optimization and reranking experiments.
- [ ] Larger evaluation dataset with Precision@K, Recall@K, MRR and NDCG.
- [ ] Answer evaluation using faithfulness and relevance metrics.
- [ ] Improved source attribution and citation validation.
- [ ] Persistent, scalable vector database deployment.
- [ ] API development and production deployment.

## Current Limitations

- Initial evaluation is based on a small, manually labelled test dataset.
- Vector storage currently uses local Qdrant persistence.
- The application currently runs through the command line.
- Answer quality depends on retrieval quality and the available document context.
- No systematic performance benchmark has been conducted across different document types.

## Repository

[GitHub – RAG Implementation](https://github.com/VimalChamyal/RAG_Implementation)

---

**Author:** Vimal Chamyal

_An ongoing implementation project exploring the architecture, engineering, evaluation, and deployment of Retrieval-Augmented Generation systems._
