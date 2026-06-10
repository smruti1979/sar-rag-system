# src/ingest.py
import os
import glob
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

def ingest_all_pdfs_from_folder(folder_path: str = "data/raw_docs"):
    """
    Scans the directory for all PDF files, chunks them, and uploads 
    them seamlessly to the Qdrant Cloud Cluster.
    """
    collection_name = "cospas_sarsat_free_docs"
    
    # 1. Initialize or connect to the collection
    init_collection(collection_name)
    
    client = get_qdrant_client()
    dense_model = SentenceTransformer("BAAI/bge-small-en-v1.5")
    sparse_tokenizer = Tokenizer.from_pretrained("bert-base-uncased")
    
    # Find all PDF paths inside the target directory
    pdf_files = glob.glob(os.path.join(folder_path, "*.pdf"))
    
    if not pdf_files:
        print(f"⚠️ No PDF documentation files discovered inside folder path: '{folder_path}'")
        return

    print(f"📚 Discovered {len(pdf_files)} manuals for ingestion pipeline processing.")
    
    # Get current collection point count to safely increment ID indices without overwriting previous runs
    try:
        current_points = client.get_collection(collection_name=collection_name).points_count
        point_id = current_points if current_points is not None else 0
    except Exception:
        point_id = 0

    # 2. Main processing loop for multiple files
    for pdf_path in pdf_files:
        filename = os.path.basename(pdf_path)
        print(f"📖 Processing: {filename}...")
        
        try:
            reader = PdfReader(pdf_path)
            points = []
            
            for page_num, page in enumerate(reader.pages):
                text = page.extract_text()
                if not text:
                    continue
                    
                # Split content into paragraphs
                paragraphs = [p.strip() for p in text.split("\n\n") if len(p.strip()) > 50]
                
                for paragraph in paragraphs:
                    # Generate Dense conceptual mathematical vector arrays
                    dense_vec = dense_model.encode(paragraph).tolist()
                    
                    # Generate Unique lexical token arrays
                    encoding = sparse_tokenizer.encode(paragraph)
                    sparse_vec = _prepare_sparse_vector(encoding)
                    
                    # Build individual data point packet
                    points.append({
                        "id": point_id,
                        "vector": {
                            "dense": dense_vec,
                            "sparse": sparse_vec
                        },
                        "payload": {
                            "doc_id": filename, # Tracks source manual file name natively
                            "page": page_num + 1, # Normalizes starting index page count tracking labels
                            "text": paragraph
                        }
                    })
                    point_id += 1
            
            # Batch upload current manual payload packets
            if points:
                print(f"   ⬆️ Uploading {len(points)} vector chunks to cloud layer...")
                client.upsert(collection_name=collection_name, points=points)
                print(f"   ✅ Fully indexed: {filename}")
                
        except Exception as e:
            print(f"   ❌ Execution failure parsing file {filename}: {str(e)}")

    print(f"\n🎉 INGESTION COMPLETE: System repository currently tracks {point_id} total active data points.")
