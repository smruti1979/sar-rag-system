# src/ingest.py
import os
import glob
import time
from pypdf import PdfReader
from tokenizers import Tokenizer
from sentence_transformers import SentenceTransformer
from src.database import get_qdrant_client, init_collection

def _prepare_sparse_vector(encoding):
    """Consolidates duplicate token indices and sums their occurrences."""
    raw_indices = encoding.ids
    index_weights = {}
    for token_id in raw_indices:
        if token_id in index_weights:
            index_weights[token_id] += 1.0
        else:
            index_weights[token_id] = 1.0
            
    sorted_unique_indices = sorted(index_weights.keys())
    values = [index_weights[idx] for idx in sorted_unique_indices]
    
    return {
        "indices": sorted_unique_indices,
        "values": values
    }

def ingest_all_pdfs_from_folder(folder_path: str = "data/raw_docs", batch_size: int = 50):
    """
    Scans directory for PDFs, chunks text, and uploads them in small batches 
    to prevent network write timeouts on free-tier infrastructure.
    """
    collection_name = "cospas_sarsat_free_docs"
    
    # Initialize database connection configuration layout
    init_collection(collection_name)
    
    client = get_qdrant_client()
    dense_model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    sparse_tokenizer = Tokenizer.from_pretrained("bert-base-uncased")
    
    pdf_files = glob.glob(os.path.join(folder_path, "*.pdf"))
    if not pdf_files:
        print(f"⚠️ No PDF documentation files discovered inside: '{folder_path}'")
        return

    print(f"📚 Discovered {len(pdf_files)} manuals for ingestion pipeline processing.")
    
    # Dynamically verify point tracker safely to avoid accidental record overwrites
    try:
        current_points = client.get_collection(collection_name=collection_name).points_count
        point_id = current_points if current_points is not None else 0
    except Exception:
        point_id = 0

    for pdf_path in pdf_files:
        filename = os.path.basename(pdf_path)
        print(f"📖 Processing: {filename}...")
        
        try:
            reader = PdfReader(pdf_path)
            all_file_points = []
            
            # 1. Parse manual structure locally first
            for page_num, page in enumerate(reader.pages):
                text = page.extract_text()
                if not text:
                    continue
                    
                paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 50]
                
                for paragraph in paragraphs:
                    dense_vec = dense_model.encode(paragraph).tolist()
                    encoding = sparse_tokenizer.encode(paragraph)
                    sparse_vec = _prepare_sparse_vector(encoding)
                    
                    all_file_points.append({
                        "id": point_id,
                        "vector": {
                            "dense": dense_vec,
                            "sparse": sparse_vec
                        },
                        "payload": {
                            "doc_id": filename,
                            "page": page_num + 1,
                            "text": paragraph
                        }
                    })
                    point_id += 1
            
            # 2. FIX: Stream points in controlled batches instead of uploading everything at once
            total_points = len(all_file_points)
            if total_points > 0:
                print(f"   ⚙️ Generated {total_points} total chunks. Uploading in batches of {batch_size}...")
                
                for i in range(0, total_points, batch_size):
                    batch = all_file_points[i : i + batch_size]
                    
                    # Exponential retry logic back-off for maximum network resilience
                    for attempt in range(3):
                        try:
                            client.upsert(collection_name=collection_name, points=batch)
                            break  # Success, leave retry loop
                        except Exception as e:
                            if attempt == 2:  # Final attempt failed
                                raise e
                            print(f"   ⚠️ Batch upload stalled. Retrying step in 2s... (Error: {str(e)})")
                            time.sleep(2)
                            
                print(f"   ✅ Successfully indexed: {filename}")
                
        except Exception as e:
            print(f"   ❌ Execution failure parsing file {filename}: {str(e)}")

    print(f"\n🎉 INGESTION COMPLETE: System repository currently tracks {point_id} total active data points.")
