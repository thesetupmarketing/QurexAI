import json
import re

class FactChecker:
    """
    Cross-references the generated answer with established facts from Knowledge Memory 
    to prevent hallucinations.
    """
    def __init__(self, reasoning_engine, knowledge_memory=None):
        self.reasoning = reasoning_engine
        self.knowledge_memory = knowledge_memory
        
    def check_facts(self, draft_answer: str, context: str) -> dict:
        """
        Analyzes the draft answer for factual accuracy against the context.
        Returns a dict: {"is_factual": bool, "hallucinations": list[str]}
        """
        prompt = (
            "You are a strict Fact Checking AI.\n"
            f"Context / Source Truth:\n{context}\n\n"
            f"Draft Answer:\n{draft_answer}\n\n"
            "Identify any facts, numbers, or claims in the Draft Answer that CONTRADICT or are "
            "completely unsupported by the Context. If the context is empty, ignore general knowledge claims.\n"
            "Output ONLY a JSON dict with:\n"
            "- 'is_factual': boolean (false if there are hallucinations/contradictions)\n"
            "- 'hallucinations': list of strings detailing the false claims."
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
                "is_factual": data.get("is_factual", True),
                "hallucinations": data.get("hallucinations", [])
            }
        except Exception as e:
            print(f"[FactChecker] Error during fact checking: {e}")
            return {"is_factual": True, "hallucinations": []}
