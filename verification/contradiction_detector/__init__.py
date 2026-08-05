import json
import re
from typing import List, Dict

class ContradictionDetector:
    """
    Detects if the AI's generated answer contradicts previous constraints 
    set by the user in the conversation history.
    """
    def __init__(self, reasoning_engine):
        self.reasoning = reasoning_engine
        
    def detect(self, draft_answer: str, user_prompt: str, history: List[Dict[str, str]]) -> dict:
        """
        Analyzes the draft answer against the user's prompt and conversation history.
        Returns a dict: {"has_contradiction": bool, "details": str}
        """
        # Format history
        history_text = ""
        for msg in history[-4:]: # Only look at the last few turns
            history_text += f"{msg.get('role', 'unknown').capitalize()}: {msg.get('content', '')}\n"
            
        prompt = (
            "You are a Logic and Consistency Checker.\n"
            f"Conversation History:\n{history_text}\n"
            f"Current User Request: {user_prompt}\n"
            f"AI's Draft Answer: {draft_answer}\n\n"
            "Analyze the AI's Draft Answer. Does it explicitly CONTRADICT a rule, constraint, or fact "
            "established in the Conversation History or Current User Request? (e.g., User asked for metric, AI used imperial).\n"
            "Output ONLY a JSON dict with:\n"
            "- 'has_contradiction': boolean\n"
            "- 'details': a string explaining the contradiction, or 'None' if none found."
        )
        
        try:
            res = self.reasoning.generate_draft(
                question=prompt,
                context={},
                history=[],
                mode="chat",
                temperature=0.1
            )
            answer = res.get("draft_answer", "").strip()
            answer = re.sub(r'<thought>.*?</thought>', '', answer, flags=re.DOTALL).strip()
            answer = re.sub(r'```json|```', '', answer).strip()
            
            if "{" in answer and "}" in answer:
                answer = answer[answer.find("{"):answer.rfind("}")+1]
            
            data = json.loads(answer)
            return {
                "has_contradiction": data.get("has_contradiction", False),
                "details": data.get("details", "None")
            }
        except Exception as e:
            print(f"[ContradictionDetector] Error during detection: {e}")
            return {"has_contradiction": False, "details": "Error during detection."}
