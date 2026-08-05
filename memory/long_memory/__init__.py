import os
import sqlite3
import re
from datetime import datetime, timezone
from dotenv import load_dotenv
load_dotenv()

class LongTermMemory:
    """Interfaces with SQLite to store and retrieve long-term knowledge using FTS5 semantic search."""
    def __init__(self):
        # The database is stored in the project root
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.db_path = os.path.join(base_dir, "memory.db")
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # We upgrade to FTS5 for much faster and highly relevant text searches
        cursor.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS long_term_memory_fts USING fts5(
                content,
                importance_score UNINDEXED,
                timestamp UNINDEXED
            )
        """)
        conn.commit()
        conn.close()
        
        self.use_chroma = False
        self.chroma_collection = None
        
        # Phase 2: Attempt to initialize Vector DB (ChromaDB)
        # TEMPORARILY DISABLED to fix startup hang (likely caused by a corrupted/incomplete chromadb installation)
        self.use_chroma = False
        print("[MEMORY] ChromaDB initialization skipped. Falling back to SQLite FTS5.", flush=True)
            
    def _get_nemotron_embedding(self, text: str) -> list:
        import requests
        api_key = os.environ.get("NVIDIA_API_KEY")
        if not api_key: return None
        url = "https://integrate.api.nvidia.com/v1/embeddings"
        payload = {
            "input": [text],
            "model": "nvidia/llama-nemotron-embed-1b-v2",
            "input_type": "query"
        }
        headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
        try:
            res = requests.post(url, headers=headers, json=payload, timeout=5)
            if res.status_code == 200:
                return res.json().get("data", [{}])[0].get("embedding", None)
        except: pass
        return None
        
    def save_memory(self, content: str, importance_score: float):
        ts = datetime.now(timezone.utc).isoformat()
        
        if self.use_chroma:
            try:
                import hashlib
                doc_id = hashlib.md5(content.encode()).hexdigest()
                vector = self._get_nemotron_embedding(content)
                if vector:
                    self.chroma_collection.add(
                        documents=[content],
                        embeddings=[vector],
                        metadatas=[{"importance": importance_score, "timestamp": ts}],
                        ids=[doc_id]
                    )
                    return # Successfully saved to Vector DB
            except Exception as e:
                print(f"[MEMORY] ChromaDB Save Error: {e}. Falling back to FTS5.", flush=True)

        # Fallback to SQLite FTS5
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO long_term_memory_fts (content, importance_score, timestamp) VALUES (?, ?, ?)",
            (content, importance_score, ts)
        )
        conn.commit()
        conn.close()
        
    def retrieve_important_memories(self, threshold: float = 0.5, limit: int = 5):
        """Fallback retrieval for the most important recent memories if no specific search query exists."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "SELECT content FROM long_term_memory_fts WHERE importance_score >= ? ORDER BY timestamp DESC LIMIT ?",
            (threshold, limit)
        )
        rows = cursor.fetchall()
        conn.close()
        return [row[0] for row in rows]

    def search_memories(self, query: str, limit: int = 5):
        """Perform a semantic vector search, falling back to full-text search."""
        
        if self.use_chroma:
            try:
                vector = self._get_nemotron_embedding(query)
                if vector:
                    results = self.chroma_collection.query(
                        query_embeddings=[vector],
                        n_results=limit
                    )
                    docs = results.get("documents", [[]])[0]
                    if docs:
                        return docs
            except Exception as e:
                print(f"[MEMORY] ChromaDB Search Error: {e}. Falling back to FTS5.", flush=True)

        # Fallback to SQLite FTS5
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        _STOPWORDS = {
            "the", "and", "but", "for", "with", "about", "into", "over",
            "after", "from", "that", "this", "they", "them", "what", "which",
            "when", "where", "how", "why", "are", "was", "were", "been", "have",
            "has", "had", "does", "did", "can", "could", "should", "would", "will"
        }
        
        clean_query = re.sub(r'[^a-zA-Z0-9\s]', '', query).strip().lower()
        words = [w for w in clean_query.split() if w not in _STOPWORDS and len(w) > 1]
        
        if not words:
            conn.close()
            return []
            
        fts_query = " OR ".join(words)
        
        try:
            cursor.execute(
                "SELECT content FROM long_term_memory_fts WHERE long_term_memory_fts MATCH ? ORDER BY rank LIMIT ?",
                (fts_query, limit)
            )
            rows = cursor.fetchall()
        except sqlite3.OperationalError:
            rows = []
            
        conn.close()
        return [row[0] for row in rows]
