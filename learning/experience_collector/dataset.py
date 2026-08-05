import sys
import os
import json
import html
from bs4 import BeautifulSoup

base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(base_dir)

from memory.long_memory import LongTermMemory

class DatasetBuilder:
    """Phase 1: Builds structured ChatML dataset for QurexAI dynamically from SQLite memory"""
    
    @staticmethod
    def clean_text(text: str) -> str:
        if not text:
            return ""
        # Unescape HTML entities (e.g., &#x27; -> ')
        text = html.unescape(text)
        # Strip all HTML tags
        text = BeautifulSoup(text, "html.parser").get_text()
        # Clean up newlines and spaces
        text = text.replace("\n", " ").strip()
        return text

    @staticmethod
    def get_core_dataset():
        memory_db = LongTermMemory()
        
        # Fetch all memories (we set threshold to 0.0 to get everything for training)
        memories = memory_db.retrieve_important_memories(threshold=0.0, limit=9999999)
        
        training_data = []
        
        for mem in memories:
            try:
                # 1. New Pipeline: Parse strict role-based JSON structure (Phase 1, 2, 3, etc.)
                data = json.loads(mem)
                if "messages" in data:
                    # Extract all messages except the last one as input, and the last one as output
                    # Assuming the last message is from the assistant
                    if len(data["messages"]) > 0 and data["messages"][-1].get("role") == "assistant":
                        input_msgs = data["messages"][:-1]
                        output_msg = data["messages"][-1].get("content", "")
                        
                        formatted_seq = ""
                        for msg in input_msgs:
                            role = msg.get("role", "user")
                            content = DatasetBuilder.clean_text(msg.get("content", ""))
                            if role == "user":
                                formatted_seq += f"User: {content}\n"
                            elif role == "system":
                                formatted_seq += f"System: {content}\n"
                            else:
                                formatted_seq += f"Assistant: {content}\n"
                        
                        formatted_seq += "Assistant:"
                        
                        training_data.append({
                            "input": formatted_seq.strip(),
                            "output": DatasetBuilder.clean_text(output_msg)
                        })
            except:
                pass
                
            # 2. Raw Knowledge Text for Pre-training
            if mem.startswith("[KNOWLEDGE] "):
                knowledge_text = mem.replace("[KNOWLEDGE] ", "").strip()
                # Feed raw text without Q&A formatting so the AI learns to predict pure facts
                training_data.append({
                    "input": DatasetBuilder.clean_text(knowledge_text),
                    "output": "" 
                })
                continue
                
            # 3. Legacy Fallback: Parse old string formatting if any remains
            if mem.startswith("If asked '") and "', respond with '" in mem:
                try:
                    parts = mem.replace("If asked '", "").split("', respond with '")
                    q = DatasetBuilder.clean_text(parts[0])
                    a = DatasetBuilder.clean_text(parts[1][:-1]) # remove trailing quote
                    
                    system_prompt = "You are QurexAI, a helpful, intelligent, bilingual (Hindi-English) AI assistant with coding and reasoning skills."
                    training_data.append({
                        "input": f"System: {system_prompt}\nUser: {q}\nAssistant:",
                        "output": a
                    })
                except:
                    pass
                
        return training_data

def build_training_data():
    return DatasetBuilder.get_core_dataset()