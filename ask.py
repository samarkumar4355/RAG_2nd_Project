
# STEP 1: IMPORT LIBRARIES


from pathlib import Path

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from evaluation import hit_rate_at_k, reciprocal_rank



# STEP 2: CONFIGURATION


BASE_DIR = Path(__file__).resolve().parent

PDF_PATH = BASE_DIR / "policy.pdf"
DB_PATH = BASE_DIR / "chroma_db"

COLLECTION_NAME = "my_documents"
TOP_K = 4



# STEP 3: LOAD PDF


if not PDF_PATH.exists():
    raise FileNotFoundError(f"PDF not found: {PDF_PATH}")

loader = PyPDFLoader(str(PDF_PATH))

documents = loader.load()

print("Total pages:", len(documents))



# STEP 4: CHUNKING


splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=120
)

chunks = splitter.split_documents(documents)

print("Total chunks:", len(chunks))



# STEP 5: FILTERING


filtered_chunks = []

for chunk in chunks:
    if len(chunk.page_content.strip()) > 50:
        filtered_chunks.append(chunk)

print("Chunks after filtering:", len(filtered_chunks))


# ==========================================
# STEP 6: CREATE CHUNK IDs
# ==========================================

chunk_ids = []

for i, chunk in enumerate(filtered_chunks):

    chunk_id = f"chunk_{i}"

    chunk_ids.append(chunk_id)

    chunk.metadata["chunk_id"] = chunk_id


# ==========================================
# STEP 7: CREATE EMBEDDINGS
# ==========================================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Embedding model loaded!")


# ==========================================
# STEP 8: INITIALIZE CHROMADB
# ==========================================

db = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=str(DB_PATH)
)

# Rebuild the collection to avoid duplicate
# documents and ensure chunk IDs are stored.

db.delete_collection()

db = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=str(DB_PATH)
)


# ==========================================
# STEP 9: STORE DOCUMENTS
# ==========================================

db.add_documents(
    documents=filtered_chunks,
    ids=chunk_ids
)

print("Documents successfully stored in ChromaDB!")


# ==========================================
# STEP 10: QUESTION ANSWERING
# ==========================================

print("\n================================")
print("       RAG QUESTION SYSTEM")
print("================================")

while True:

    question = input("\nAsk a question (type exit to stop): ").strip()

    if question.lower() == "exit":
        print("Exiting RAG system...")
        break

    if not question:
        print("Please enter a question.")
        continue

    # Retrieve relevant chunks

    results = db.similarity_search(
        query=question,
        k=TOP_K
    )

    print("\n========== RETRIEVED RESULTS ==========\n")

    retrieved_ids = []

    for i, result in enumerate(results):

        chunk_id = result.metadata.get("chunk_id", "Unknown")

        retrieved_ids.append(chunk_id)

        page = result.metadata.get("page", 0) + 1

        print(f"Result: {i + 1}")
        print("Chunk ID:", chunk_id)
        print("Page:", page)
        print("Content:", result.page_content)
        print("-" * 60)

    # ======================================
    # STEP 11: RETRIEVAL EVALUATION
    # ======================================

    print("\n========== EVALUATION ==========")

    print("Retrieved Chunk IDs:", retrieved_ids)

    relevant_input = input(
        "Enter relevant chunk IDs separated by commas "
        "(or press Enter to skip evaluation): "
    ).strip()

    if relevant_input:

        relevant_ids = [
            item.strip()
            for item in relevant_input.split(",")
            if item.strip()
        ]

        hit_rate = hit_rate_at_k(
            retrieved_ids,
            relevant_ids,
            k=TOP_K
        )

        mrr = reciprocal_rank(
            retrieved_ids,
            relevant_ids
        )

        print("\n========== EVALUATION RESULTS ==========")

        print(f"Hit Rate @ {TOP_K}: {hit_rate}")
        print(f"Mean Reciprocal Rank (MRR): {mrr:.4f}")

    else:
        print("Evaluation skipped.")

    print("\n" + "=" * 60)