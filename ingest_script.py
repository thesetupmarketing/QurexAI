import os
import json
import sqlite3
from datetime import datetime, timezone
from dotenv import load_dotenv
load_dotenv()

def ingest():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    db_path = os.path.join(base_dir, "memory.db")
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS long_term_memory (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            content TEXT,
            importance_score REAL,
            timestamp TEXT
        )
    """)
    conn.commit()
    
    docs = []
    count = 0
    batch_size = 1000
    
    dataset_path = 'd:\\qurexai_dataset.jsonl'
    if not os.path.exists(dataset_path):
        print(f"Dataset file {dataset_path} not found. Skipping ingest.")
        conn.close()
        return
        
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line: continue
            try:
                item = json.loads(line)
                if 'prompt' in item and 'response' in item:
                    mem = f"If asked '{item['prompt']}', respond with '{item['response']}'"
                    docs.append((mem, 0.9, datetime.now(timezone.utc).isoformat()))
                    count += 1
                    
                    if len(docs) >= batch_size:
                        cursor.executemany(
                            "INSERT INTO long_term_memory (content, importance_score, timestamp) VALUES (?, ?, ?)",
                            docs
                        )
                        conn.commit()
                        docs = []
            except Exception as e:
                pass
                
    if docs:
        cursor.executemany(
            "INSERT INTO long_term_memory (content, importance_score, timestamp) VALUES (?, ?, ?)",
            docs
        )
        conn.commit()
        
    conn.close()
    print(f"Successfully ingested {count} lines into the AI's memory!")

if __name__ == '__main__':
    ingest()

