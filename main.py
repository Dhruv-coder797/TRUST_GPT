import os
import pickle
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from modules.query import process_query
from modules.retriever import retrieve
from modules.context_builder import build_context
from modules.generator import generate_answer
from modules.verifier import verify
from modules.trust_score import compute_trust_score
from utils.faiss_index import build_index

# Path to preprocessed data
_PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "data", "processed")


def main():
    """Run the Trust-aware RAG pipeline."""
    print("=" * 50)
    print("TRUST-AWARE RAG PIPELINE - PROTOTYPE")
    print("=" * 50)

    # 1. Load preprocessed chunks and build index
    print("\n[1] Loading preprocessed data and building FAISS index...")
    chunks_path = os.path.join(_PROCESSED_DIR, "squad_chunks.pkl")
    with open(chunks_path, "rb") as f:
        processed_chunks = pickle.load(f)
    print(f"   Loaded {len(processed_chunks)} preprocessed chunks")

    print("   Building FAISS index...")
    index, chunk_texts = build_index(processed_chunks)
    print(f"   Index built on {len(chunk_texts)} chunks")

    # 2. User query
    print("\n[2] Processing query...")
    query = input("   Enter your query: ").strip()
    if not query:
        print("   Error: Empty query. Please provide a valid query.")
        return None
    print(f"   User query: {query}")

    cleaned_query, query_vector = process_query(query)

    # 3. Retrieve
    print("\n[3] Retrieving relevant documents...")
    docs = retrieve(query_vector, index, chunk_texts, k=3)
    print(f"   Retrieved {len(docs)} documents")

    # 4. Context builder
    print("\n[4] Building context...")
    context = build_context(docs)
    print(f"   Context length: {len(context)} chars")

    # 5. Generator
    print("\n[5] Generating answer...")
    answer = generate_answer(cleaned_query, context)
    print(f"   Answer: {answer}")

    # 6. NLI Verifier
    print("\n[6] Verifying answer with NLI...")
    label, score = verify(context, answer)
    print(f"   NLI Label: {label}")
    print(f"   NLI Score: {score:.4f}")

    # 7. Trust Score
    print("\n[7] Computing trust score...")
    trust_score = compute_trust_score(label, score)
    print(f"   Trust Score: {trust_score:.4f}")

    # 8. Final output
    print("\n" + "=" * 50)
    print("FINAL OUTPUT")
    print("=" * 50)
    print(f"Answer: {answer}")
    print(f"Trust Score: {trust_score:.4f}")
    print(f"NLI Label: {label}")

    return {
        "answer": answer,
        "trust_score": trust_score,
        "nli_label": label
    }


if __name__ == "__main__":
    result = main()