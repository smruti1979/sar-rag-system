# src/pipeline.py
import os
import time
from groq import Groq  
from tokenizers import Tokenizer
from sentence_transformers import CrossEncoder, SentenceTransformer
from qdrant_client import models
from src.database import get_qdrant_client

class FreeProductionRAG:
    def __init__(self):
        self.client = get_qdrant_client()
        self.dense_model = SentenceTransformer("BAAI/bge-small-en-v1.5")
        self.sparse_tokenizer = Tokenizer.from_pretrained("bert-base-uncased")
        self.reranker = CrossEncoder("BAAI/bge-reranker-base")
        
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("CRITICAL ERROR: GROQ_API_KEY is missing from your environment or .env file.")

        self.llm_client = Groq(api_key=api_key)
        self.collection_name = "cospas_sarsat_free_docs"
        # self.llm_model = "llama-3.3-70b-versatile"
        self.llm_model = "llama-3.1-8b-instant"

    def _get_sparse_vector(self, text: str):
        encoding = self.sparse_tokenizer.encode(text)
        raw_indices = encoding.ids
        
        index_weights = {}
        for token_id in raw_indices:
            if token_id in index_weights:
                index_weights[token_id] += 1.0
            else:
                index_weights[token_id] = 1.0
                
        sorted_unique_indices = sorted(index_weights.keys())
        values = [index_weights[idx] for idx in sorted_unique_indices]
        
        return {"indices": sorted_unique_indices, "values": values}

    def run(self, query: str) -> dict:
        start_time = time.perf_counter()
        
        dense_vec = self.dense_model.encode(query).tolist()
        sparse_raw = self._get_sparse_vector(query)
        
        # Hybrid Search using Reciprocal Rank Fusion (RRF)
        hybrid_response = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(
                    query=dense_vec, 
                    using="dense", 
                    limit=10
                ),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse_raw["indices"], 
                        values=sparse_raw["values"]
                    ), 
                    using="sparse", 
                    limit=10
                )
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=10
        )
        
        candidates = {hit.id: hit for hit in hybrid_response.points}
                
        if not candidates:
            return {"answer": "INSUFFICIENT_CONTEXT_ERROR", "latency_ms": 0, "chunks_used": []}
            
        # Cross-Encoder Reranking
        pairs = [[query, c.payload["text"]] for c in candidates.values()]
        scores = self.reranker.predict(pairs)
        for idx, score in enumerate(scores):
            list(candidates.values())[idx].score = float(score)
            
        top_chunks = sorted(candidates.values(), key=lambda x: x.score, reverse=True)[:3]
        
        context_str = ""
        for idx, chunk in enumerate(top_chunks):
            context_str += f"[Doc ID: {idx}] (Source: {chunk.payload['doc_id']}, Page: {chunk.payload['page']})\nText: {chunk.payload['text']}\n\n"
            
        system_prompt = (
            "You are an automated Search and Rescue assistant answering queries strictly based on context blocks.\n"
            "Every factual assertion MUST end with its source token identifier (e.g. [Doc ID: 0]).\n"
            "If the text does not supply the answer, respond explicitly with: INSUFFICIENT_CONTEXT_ERROR."
        )
        
        response = self.llm_client.chat.completions.create(
            model=self.llm_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Context:\n{context_str}\n\nQuery: {query}"}
            ],
            temperature=0.0
        )
        
        # FIX: Swapped out object-dot notation for standard SDK dictionary index extraction
        try:
            answer_text = response.choices[0].message.content
        except AttributeError:
            answer_text = response.choices[0]['message']['content']
            
        return {
            "answer": answer_text,
            "latency_ms": (time.perf_counter() - start_time) * 1000,
            "chunks_used": [c.payload["text"] for c in top_chunks]
        }
