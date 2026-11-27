
# STEP 1: IMPORT LIBRARIES


from pathlib import Path

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma



# STEP 2: CONFIGURATION


BASE_DIR = Path(__file__).resolve().parent

DB_PATH = BASE_DIR / "chroma_db"

COLLECTION_NAME = "my_documents"

TOP_K = 4



# STEP 3: HIT RATE @ K


def hit_rate_at_k(retrieved_ids, relevant_ids, k=5):

    """
    Checks whether at least one relevant document
    appears in the top K retrieved documents.

    Returns:
        1 if a relevant document is found.
        0 otherwise.
    """

    top_k = retrieved_ids[:k]

    return int(
        any(doc_id in relevant_ids for doc_id in top_k)
    )



# STEP 4: RECIPROCAL RANK


def reciprocal_rank(retrieved_ids, relevant_ids):

    """
    Finds the rank of the first relevant document.

    Formula:
        RR = 1 / rank

    Returns:
        Reciprocal rank if relevant document is found.
        0 otherwise.
    """

    for rank, doc_id in enumerate(retrieved_ids, start=1):

        if doc_id in relevant_ids:
            return 1 / rank

    return 0.0



# STEP 5: INITIALIZE VECTOR DATABASE


def load_database():

    if not DB_PATH.exists():
        raise FileNotFoundError(
            "ChromaDB not found. Run ask.py first."
        )

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(DB_PATH)
    )

    return db



# STEP 6: EVALUATE MULTIPLE QUESTIONS


def evaluate_rag():

    db = load_database()

    total_hit_rate = 0
    total_mrr = 0
    total_questions = 0

    print("\n====================================")
    print("       RAG EVALUATION SYSTEM")
    print("====================================")

    while True:

        question = input(
            "\nEnter evaluation question (or exit): "
        ).strip()

        if question.lower() == "exit":
            break

        if not question:
            print("Please enter a question.")
            continue

        # Retrieve documents

        results = db.similarity_search(
            query=question,
            k=TOP_K
        )

        retrieved_ids = [
            result.metadata.get("chunk_id", "")
            for result in results
        ]

        print("\nRetrieved Chunk IDs:")

        for rank, chunk_id in enumerate(retrieved_ids, start=1):
            print(f"{rank}. {chunk_id}")

        # Get ground-truth relevant IDs

        relevant_input = input(
            "\nEnter relevant chunk IDs separated by commas: "
        ).strip()

        relevant_ids = [
            item.strip()
            for item in relevant_input.split(",")
            if item.strip()
        ]

        if not relevant_ids:
            print("Please provide at least one relevant chunk ID.")
            continue

        # Calculate metrics

        hit_rate = hit_rate_at_k(
            retrieved_ids,
            relevant_ids,
            TOP_K
        )

        mrr = reciprocal_rank(
            retrieved_ids,
            relevant_ids
        )

        total_hit_rate += hit_rate
        total_mrr += mrr

        total_questions += 1

        # Display individual results

        print("\n========== QUESTION RESULTS ==========")

        print("Hit Rate @", TOP_K, ":", hit_rate)

        print("Reciprocal Rank:", round(mrr, 4))

        print("======================================")

    # ======================================
    # STEP 7: FINAL AVERAGE RESULTS
    # ======================================

    if total_questions > 0:

        average_hit_rate = total_hit_rate / total_questions

        average_mrr = total_mrr / total_questions

        print("\n====================================")
        print("       FINAL EVALUATION")
        print("====================================")

        print("Total Questions:", total_questions)

        print(
            "Average Hit Rate @",
            TOP_K,
            ":",
            round(average_hit_rate, 4)
        )

        print(
            "Mean Reciprocal Rank (MRR):",
            round(average_mrr, 4)
        )

        print("====================================")

    else:

        print("\nNo questions were evaluated.")



# STEP 8: MAIN


if __name__ == "__main__":

    evaluate_rag()