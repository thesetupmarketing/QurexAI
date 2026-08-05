import json
import re
from typing import List, Dict

class QualityEvaluator:
    """
    Evaluates past interactions to identify failures and generate corrected
    training data for continuous learning.
    """
    def __init__(self, reasoning_engine, memory_system):
        self.reasoning = reasoning_engine
        self.memory = memory_system
        
    def evaluate_session(self, history: List[Dict[str, str]]) -> int:
        """
        Reviews a conversation history. If it finds a mistake that was corrected by the user 
        or the verification engine, it extracts the corrected 'ideal' behavior and saves it 
        to the long-term memory for future training.
        Returns the number of new training pairs generated.
        """
        if len(history) < 2:
            return 0
            
        history_text = ""
        for i, msg in enumerate(history):
            history_text += f"[{i}] {msg.get('role', 'unknown').capitalize()}: {msg.get('content', '')}\n"
            
        prompt = (
            "You are an AI Quality Evaluator and Auto-Trainer.\n"
            f"Review this conversation history:\n{history_text}\n\n"
            "Identify if the Assistant made any mistakes, hallucinations, or failed to follow instructions "
            "that were later corrected (either by the user complaining, or by internal verification).\n"
            "If there is a clear lesson to be learned, generate an 'ideal' Prompt-Response pair that represents "
            "how the Assistant SHOULD have answered.\n"
            "Output ONLY a JSON list of dictionaries with 'prompt' and 'ideal_response'. "
            "If no corrections are needed, output an empty list []."
        )
        
        try:
            res = self.reasoning.generate_draft(
                question=prompt,
                context={},
                history=[],
                mode="chat",
                temperature=0.2
            )
            answer = res.get("draft_answer", "").strip()
            answer = re.sub(r'<thought>.*?</thought>', '', answer, flags=re.DOTALL).strip()
            answer = re.sub(r'```json|```', '', answer).strip()
            
            if "[" in answer and "]" in answer:
                answer = answer[answer.find("["):answer.rfind("]")+1]
            
            data = json.loads(answer)
            
            added_count = 0
            if isinstance(data, list):
                for item in data:
                    prompt_val = item.get("prompt")
                    response_val = item.get("ideal_response")
                    if prompt_val and response_val:
                        # Save the corrected behavior to memory as training data
                        mem = f"If asked '{prompt_val}', respond with '{response_val}'"
                        self.memory.save_memory(mem, importance_score=0.95)
                        added_count += 1
                        
            return added_count
        except Exception as e:
            print(f"[QualityEvaluator] Error during evaluation: {e}")
            return 0
