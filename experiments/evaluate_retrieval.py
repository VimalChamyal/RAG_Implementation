
from src.retrieval.search import retrieve_chunks


# Evaluation dataset
# Relevant pages are manually identified from the book.
TEST_CASES = [
    {
        "question": (
            "What happened during the first experimental "
            "launch of India's SLV-3 rocket, and what did "
            "Abdul Kalam learn from the failure?"
        ),
        "relevant_pages": [59, 61]
    }
]


def evaluate_retrieval(test_cases, k_values=[3, 5, 10]):

    total_queries = len(test_cases)

    for k in k_values:
        hits = 0
        total_recall = 0
        total_reciprocal_rank = 0

        print(f"\n========== EVALUATION AT K={k} ==========")

        for test in test_cases:

            results = retrieve_chunks(
                test["question"],
                top_k=k
            )

            relevant_pages = set(test["relevant_pages"])

            retrieved_pages = [
                result["page"] for result in results
            ]

            retrieved_relevant = (
                set(retrieved_pages) & relevant_pages
            )

            # Hit@K
            if retrieved_relevant:
                hits += 1

            # Recall@K
            recall = (
                len(retrieved_relevant) / len(relevant_pages)
            )

            total_recall += recall

            # Reciprocal Rank
            reciprocal_rank = 0

            for rank, result in enumerate(results, start=1):
                if result["page"] in relevant_pages:
                    reciprocal_rank = 1 / rank
                    break

            total_reciprocal_rank += reciprocal_rank

            print(f"\nQuestion: {test['question']}")
            print(f"Expected pages: {sorted(relevant_pages)}")
            print(f"Retrieved pages: {retrieved_pages}")

            for rank, result in enumerate(results, start=1):
                if result["page"] in relevant_pages:
                    print(
                        f"Relevant result found at rank {rank} | "
                        f"Page: {result['page']} | "
                        f"Score: {result['score']:.4f}"
                    )
            print(f"Recall@{k}: {recall:.2f}")
            print(f"Reciprocal Rank: {reciprocal_rank:.2f}")

        print("\n----- AGGREGATE METRICS -----")
        print(f"Hit@{k}: {hits / total_queries:.2f}")
        print(f"Recall@{k}: {total_recall / total_queries:.2f}")
        print(f"MRR@{k}: {total_reciprocal_rank / total_queries:.2f}")


if __name__ == "__main__":
    evaluate_retrieval(TEST_CASES)
