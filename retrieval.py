import json
import faiss
import numpy as np
import os
from google import genai
from dotenv import load_dotenv

load_dotenv()

# We initialize the client lazily to allow the app to start (e.g. for /health) even if API key is not yet set.
_client = None

def get_client():
    global _client
    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key or api_key == "your_api_key_here":
            raise ValueError("GEMINI_API_KEY is missing. Please set it in .env or environment variables.")
        _client = genai.Client(api_key=api_key)
    return _client

class CatalogRetriever:
    def __init__(self, catalog_path="shl_product_catalog.json"):
        self.catalog_path = catalog_path
        self.catalog = self._load_catalog()
        self.index = None

    def _load_catalog(self):
        with open(self.catalog_path, "r", encoding="utf-8") as f:
            return json.load(f, strict=False)

    def _prepare_text(self, item):
        parts = [
            f"Name: {item.get('name', '')}",
            f"Description: {item.get('description', '')}",
            f"Job Levels: {item.get('job_levels_raw', '')}",
            f"Keys: {', '.join(item.get('keys', []))}"
        ]
        return "\n".join(parts)

    def build_index_if_needed(self):
        if self.index is not None:
            return
            
        print("Building FAISS index using Gemini Embeddings...")
        texts = [self._prepare_text(item) for item in self.catalog]
        
        client = get_client()
        embeddings = []
        batch_size = 100
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            response = client.models.embed_content(
                model='gemini-embedding-2',
                contents=batch,
            )
            for emb in response.embeddings:
                embeddings.append(emb.values)
                
        embeddings_np = np.array(embeddings, dtype=np.float32)
        faiss.normalize_L2(embeddings_np)
        
        d = embeddings_np.shape[1]
        self.index = faiss.IndexFlatIP(d)
        self.index.add(embeddings_np)
        print("FAISS index built successfully.")

    def search(self, query: str, top_k: int = 15):
        if not query.strip():
            return []
            
        self.build_index_if_needed()
        
        client = get_client()
        response = client.models.embed_content(
            model='gemini-embedding-2',
            contents=query,
        )
        
        query_embedding = np.array([response.embeddings[0].values], dtype=np.float32)
        faiss.normalize_L2(query_embedding)
        
        distances, indices = self.index.search(query_embedding, top_k)
        
        results = []
        for i in range(top_k):
            idx = int(indices[0][i])
            if idx < len(self.catalog):
                item = self.catalog[idx]
                results.append(item)
        return results

retriever = CatalogRetriever()
