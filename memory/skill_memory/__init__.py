import json
import os
import sqlite3
from typing import Dict, Any, List

class SkillMemory:
    """
    Stores and retrieves procedural memory (skills, tools, and instructions) for the AI.
    This acts as the 'how-to' knowledge base using SQLite for persistence.
    """
    def __init__(self):
        # Database in the project root
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.db_path = os.path.join(base_dir, "memory.db")
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS skill_memory (
                name TEXT PRIMARY KEY,
                description TEXT,
                instructions TEXT,
                parameters TEXT
            )
        """)
        conn.commit()
        conn.close()
        
    def add_skill(self, name: str, description: str, instructions: str, parameters: dict = None):
        """
        Adds a new skill to the AI's procedural memory in the database.
        
        Args:
            name: The unique name of the skill (e.g., 'search_web').
            description: What the skill does.
            instructions: Detailed instructions or code for how to execute the skill.
            parameters: Optional dictionary defining the required parameters.
        """
        params_str = json.dumps(parameters or {})
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT OR REPLACE INTO skill_memory (name, description, instructions, parameters) VALUES (?, ?, ?, ?)",
            (name, description, instructions, params_str)
        )
        conn.commit()
        conn.close()
        
    def get_skill(self, name: str) -> Dict[str, Any]:
        """Retrieves a specific skill by its name."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT name, description, instructions, parameters FROM skill_memory WHERE name = ?", (name,))
        row = cursor.fetchone()
        conn.close()
        
        if row:
            return {
                "name": row[0],
                "description": row[1],
                "instructions": row[2],
                "parameters": json.loads(row[3]) if row[3] else {}
            }
        return None
        
    def get_all_skills(self) -> List[Dict[str, Any]]:
        """Returns a list of all available skills."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT name, description, instructions, parameters FROM skill_memory")
        rows = cursor.fetchall()
        conn.close()
        
        return [
            {
                "name": row[0],
                "description": row[1],
                "instructions": row[2],
                "parameters": json.loads(row[3]) if row[3] else {}
            }
            for row in rows
        ]
        
    def get_skill_names(self) -> List[str]:
        """Returns a list of all registered skill names."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM skill_memory")
        rows = cursor.fetchall()
        conn.close()
        return [row[0] for row in rows]
        
    def remove_skill(self, name: str) -> bool:
        """Removes a skill from memory. Returns True if removed, False if not found."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("SELECT 1 FROM skill_memory WHERE name = ?", (name,))
        exists = cursor.fetchone()
        if exists:
            cursor.execute("DELETE FROM skill_memory WHERE name = ?", (name,))
            conn.commit()
            conn.close()
            return True
            
        conn.close()
        return False
