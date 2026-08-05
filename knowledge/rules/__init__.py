import os
import json
from pathlib import Path
from typing import List

class RuleManager:
    """
    Manages global system directives and rules that the AI must always follow.
    Loads rules from JSON files in the knowledge/rules directory.
    """
    def __init__(self, rules_dir: str = None):
        if rules_dir is None:
            self.rules_dir = Path(os.path.dirname(os.path.abspath(__file__)))
        else:
            self.rules_dir = Path(rules_dir)
            
        self.rules: List[str] = []
        self._load_rules()
        
    def _load_rules(self):
        """Loads all rules from .json files in the rules directory."""
        self.rules = []
        if not self.rules_dir.exists():
            return
            
        for file_path in self.rules_dir.glob("*.json"):
            try:
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        self.rules.extend(data)
                    elif isinstance(data, dict) and "rules" in data:
                        self.rules.extend(data["rules"])
            except Exception as e:
                print(f"[RuleManager] Failed to load rules from {file_path.name}: {e}")
                
    def add_rule(self, rule: str, filename: str = "custom_rules.json"):
        """Adds a new rule and saves it to a JSON file."""
        self.rules.append(rule)
        target_file = self.rules_dir / filename
        
        # Load existing if any
        existing_rules = []
        if target_file.exists():
            try:
                with open(target_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    existing_rules = data.get("rules", []) if isinstance(data, dict) else data
            except:
                pass
                
        existing_rules.append(rule)
        
        # Save back
        try:
            with open(target_file, 'w', encoding='utf-8') as f:
                json.dump({"rules": existing_rules}, f, indent=4)
        except Exception as e:
            print(f"[RuleManager] Failed to save rule: {e}")
            
    def get_system_prompt_context(self) -> str:
        """Returns all rules formatted as a string for inclusion in the AI's system prompt."""
        if not self.rules:
            return ""
            
        context = "--- CRITICAL SYSTEM DIRECTIVES ---\n"
        context += "You must strictly adhere to the following rules:\n"
        for i, rule in enumerate(self.rules, 1):
            context += f"{i}. {rule}\n"
        context += "----------------------------------\n"
        return context
