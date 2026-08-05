import os
import sqlite3
from datetime import datetime, timezone
from dotenv import load_dotenv
load_dotenv()

class MistakeDetector:
    """Phase 11: Self-Evaluation and Mistake Detection."""
    def __init__(self):
        # Database in project root
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.db_path = os.path.join(base_dir, "memory.db")
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS errors (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                query TEXT,
                bad_answer TEXT,
                critique TEXT,
                improvement TEXT,
                timestamp TEXT
            )
        """)
        conn.commit()
        conn.close()
        
    def critique_answer(self, question: str, answer: str) -> dict:
        """Simulates AI self-critique. If it detects an error, it logs it."""
        # Mock logic
        has_error = False
        critique = "Answer looks acceptable."
        improvement = ""
        
        if len(answer) < 5:
            has_error = True
            critique = "Answer is too short."
            improvement = "Expand the answer with more context."
            self._log_mistake(question, answer, critique, improvement)
            
        return {
            "has_error": has_error,
            "critique": critique,
            "improvement": improvement
        }
        
    def _log_mistake(self, query: str, bad_answer: str, critique: str, improvement: str):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO errors (query, bad_answer, critique, improvement, timestamp) VALUES (?, ?, ?, ?, ?)",
            (query, bad_answer, critique, improvement, datetime.now(timezone.utc).isoformat())
        )
        conn.commit()
        conn.close()

