import os
import sqlite3
from datetime import datetime, timezone
import json

class ActiveMemory:
    """Stores the current context and conversation state using SQLite for session persistence."""
    def __init__(self, session_id: str = "default"):
        self.session_id = session_id
        
        # Database in the project root
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.db_path = os.path.join(base_dir, "memory.db")
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Create messages table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS active_memory_messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                role TEXT,
                content TEXT,
                timestamp DATETIME
            )
        """)
        
        # Create context variables table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS active_memory_context (
                session_id TEXT,
                key TEXT,
                value TEXT,
                PRIMARY KEY (session_id, key)
            )
        """)
        
        conn.commit()
        conn.close()
        
    def add_message(self, role: str, content: str):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Insert the new message
        cursor.execute(
            "INSERT INTO active_memory_messages (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
            (self.session_id, role, content, datetime.now(timezone.utc).isoformat())
        )
        
        # Prune conversation history if it exceeds a 20 message window
        cursor.execute("SELECT COUNT(*) FROM active_memory_messages WHERE session_id = ?", (self.session_id,))
        count = cursor.fetchone()[0]
        
        if count > 20:
            excess = count - 20
            # Delete the oldest 'excess' messages
            cursor.execute(f"""
                DELETE FROM active_memory_messages 
                WHERE id IN (
                    SELECT id FROM active_memory_messages 
                    WHERE session_id = ? 
                    ORDER BY timestamp ASC 
                    LIMIT {excess}
                )
            """, (self.session_id,))
            
        conn.commit()
        conn.close()
            
    def set_fact(self, key: str, value: str):
        """Stores a hard fact in the context dictionary (e.g. name, likes)"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT OR REPLACE INTO active_memory_context (session_id, key, value) VALUES (?, ?, ?)",
            (self.session_id, key, value)
        )
        conn.commit()
        conn.close()
        
    def get_recent_messages(self, limit: int = 5):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        # Fetch the most recent messages, but they come out in descending order
        cursor.execute("""
            SELECT role, content FROM active_memory_messages 
            WHERE session_id = ? 
            ORDER BY timestamp DESC 
            LIMIT ?
        """, (self.session_id, limit))
        rows = cursor.fetchall()
        conn.close()
        
        # Reverse them so they are chronological
        return [{"role": row[0], "content": row[1]} for row in reversed(rows)]
        
    def set_task(self, task: str):
        self.set_fact("current_task", task)
        
    def get_context(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT key, value FROM active_memory_context WHERE session_id = ?", (self.session_id,))
        rows = cursor.fetchall()
        conn.close()
        
        context_vars = {row[0]: row[1] for row in rows}
        current_task = context_vars.pop("current_task", None)
        
        return {
            "task": current_task,
            "recent_messages": self.get_recent_messages(),
            "context_variables": context_vars
        }
