# verify_retrieval.py
from dotenv import load_dotenv
# FIX: Moved load_dotenv to line 4 so environment variables load before other modules import
load_dotenv()

import os
import sys
from qdrant_client import models
from src.database import get_qdrant_client
from src.pipeline import FreeProductionRAG

def verify_system_infrastructure():
    print("🔍 [1/4] Connecting to Qdrant Cloud Storage Cluster...")
    client = get_qdrant_client()
    collection_name = "cospas_sarsat_free_docs"
    
    try:
        collection_info = client.get_collection(collection_name=collection_name)
        status = collection_info.status
        points_count = collection_info.points_count
        print(f"✅ Connection Stable. Collection Status: {status} | Total Chunks Found: {points_count}")
        
        if points_count == 0:
            print("❌ Error: The collection is empty. Run your ingestion step ('python test.py') first.")
            sys.exit(1)
    except Exception as e:
        print(f"❌ Error communicating with Qdrant collection: {str(e)}")
        sys.exit(1)

    print("\n🚀 [2/4] Initializing Local Embedding and Tokenizer Models...")
    rag = FreeProductionRAG()
    
    # -------------------------------------------------------------
    # TEST 1: Strict Lexical / Sparse Keyword Retrieval Verification
    # -------------------------------------------------------------
    print("\n🧪 [3/4] Running Sparse Keyword Matching Test...")
    keyword_query = "MN-1066-19141 frequency" 
    print(f"     Query: '{keyword_query}'")
    
    sparse_raw = rag._get_sparse_vector(keyword_query)
    
    sparse_response = rag.client.query_points(
        collection_name=collection_name,
        query=models.SparseVector(
            indices=sparse_raw["indices"],
            values=sparse_raw["values"]
        ),
        using="sparse",
        limit=3
    )
    
    if sparse_response.points:
        print(f"     ✅ Sparse Matching Functional. Retrieved {len(sparse_response.points)} chunks.")
        for idx, hit in enumerate(sparse_response.points):
            score = hit.score
            text_snippet = hit.payload['text'][:80].replace('\n', ' ')
            print(f"        [{idx}] (Score: {score:.4f}) -> {text_snippet}...")
    else:
        print("     ⚠️ Warning: Sparse search returned 0 results.")

    # -------------------------------------------------------------
    # TEST 2: Semantic / Dense Conceptual Retrieval Verification
    # -------------------------------------------------------------
    print("\n🧪 [4/4] Running Dense Conceptual Query Test...")
    conceptual_query = "What happens when an emergency signal is transmitted to satellites?"
    print(f"     Query: '{conceptual_query}'")
    
    dense_vec = rag.dense_model.encode(conceptual_query).tolist()
    
    dense_response = rag.client.query_points(
        collection_name=collection_name,
        query=dense_vec,
        using="dense",
        limit=3
    )
    
    if dense_response.points:
        print(f"     ✅ Dense Conceptual Matching Functional. Retrieved {len(dense_response.points)} chunks.")
        for idx, hit in enumerate(dense_response.points):
            score = hit.score
            text_snippet = hit.payload['text'][:80].replace('\n', ' ')
            print(f"        [{idx}] (Score: {score:.4f}) -> {text_snippet}...")
    else:
        print("     ❌ Error: Dense conceptual search failed to fetch vectors.")
        sys.exit(1)

    # -------------------------------------------------------------
    # TEST 3: End-to-End Hybrid Search + Reranking Sanity Check
    # -------------------------------------------------------------
    print("\n⚖️ Running End-to-End Hybrid + Cross-Encoder Reranking Sanity Check...")
    test_run = rag.run("emergency beacon tracking system rules")
    
    if "chunks_used" in test_run and len(test_run["chunks_used"]) > 0:
        print(f"     ✅ Hybrid Fusion + Cross-Encoder execution passed successfully.")
        print(f"     ⏱️ Pipeline Processing Latency: {test_run['latency_ms']:.2f} ms")
        print(f"\n🤖 Sample Response from LLM:\n\n{test_run['answer']}\n")
        print("🎉 ALL LOCAL RETRIEVAL PIPELINE VERIFICATIONS PASSED SUCCESSFULLY.")
    else:
        print("     ❌ Error: Hybrid pipeline executed but failed to deliver reranked documents.")
        sys.exit(1)

if __name__ == "__main__":
    verify_system_infrastructure()
