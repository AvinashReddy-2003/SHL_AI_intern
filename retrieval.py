import json
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

class CatalogRetriever:
    def __init__(self, catalog_path="shl_product_catalog.json", model_name="all-MiniLM-L6-v2"):
        self.catalog_path = catalog_path
        self.model = SentenceTransformer(model_name)
        self.catalog = self._load_catalog()
        self.index = None
        self._build_index()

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

    def _build_index(self):
        print("Building FAISS index for catalog...")
        texts = [self._prepare_text(item) for item in self.catalog]
        embeddings = self.model.encode(texts, convert_to_numpy=True)
        
        faiss.normalize_L2(embeddings)
        d = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(d)
        self.index.add(embeddings)
        print("FAISS index built successfully.")

    def search(self, query: str, top_k: int = 15):
        if not query.strip():
            return []
        
        query_embedding = self.model.encode([query], convert_to_numpy=True)
        faiss.normalize_L2(query_embedding)
        
        distances, indices = self.index.search(query_embedding, top_k)
        
        results = []
        for i in range(top_k):
            idx = int(indices[0][i])
            if idx < len(self.catalog):
                item = self.catalog[idx]
                results.append(item)
        return results

# Singleton instance to be imported by other modules
retriever = CatalogRetriever()
