# src/database.py
import os
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, SparseVectorParams
from dotenv import load_dotenv

load_dotenv()

def get_qdrant_client():
    return QdrantClient(
        url=os.getenv("QDRANT_FREE_URL"), 
        api_key=os.getenv("QDRANT_FREE_API_KEY"),
        timeout=60.0
    )

def init_collection(collection_name="cospas_sarsat_free_docs"):
    client = get_qdrant_client()
    
    # Check if collection already exists to avoid overwriting data
    collections = client.get_collections().collections
    exists = any(c.name == collection_name for c in collections)
    
    if not exists:
        client.recreate_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": VectorParams(size=384, distance=Distance.COSINE) # size 384 for bge-small
            },
            sparse_vectors_config={
                "sparse": SparseVectorParams(index={"on_disk": True})
            }
        )
        print(f"Collection '{collection_name}' successfully initialized!")
    else:
        print(f"Collection '{collection_name}' already exists.")
