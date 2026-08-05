import os
import sqlite3
from dotenv import load_dotenv
load_dotenv()

class KnowledgeExtractor:
    """Phase 3: Extracts entities and relationships from text to build a Knowledge Graph."""
    def __init__(self):
        # Database in project root
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.db_path = os.path.join(base_dir, "memory.db")
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS entities (
                name TEXT PRIMARY KEY,
                type TEXT
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS relationships (
                source_name TEXT,
                target_name TEXT,
                relation_type TEXT,
                PRIMARY KEY (source_name, target_name, relation_type)
            )
        """)
        conn.commit()
        conn.close()
        
    def extract_and_store(self, text: str):
        """Mock extraction: Apple -> Founded By -> Steve Jobs"""
        if "apple" in text.lower() and "steve jobs" in text.lower():
            self._add_relationship("Apple", "Company", "Steve Jobs", "Person", "Founded By")
            
    def _add_relationship(self, entity1: str, type1: str, entity2: str, type2: str, relation: str):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Insert/update entities
        cursor.execute(
            "INSERT OR REPLACE INTO entities (name, type) VALUES (?, ?)",
            (entity1, type1)
        )
        cursor.execute(
            "INSERT OR REPLACE INTO entities (name, type) VALUES (?, ?)",
            (entity2, type2)
        )
        
        # Insert relation
        cursor.execute(
            "INSERT OR IGNORE INTO relationships (source_name, target_name, relation_type) VALUES (?, ?, ?)",
            (entity1, entity2, relation)
        )
        conn.commit()
        conn.close()

