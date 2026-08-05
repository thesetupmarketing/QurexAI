import json
import re

class IntentRouter:
    """
    Analyzes the user's prompt to route the request to the appropriate subsystem.
    This acts as the 'fast thinking' dispatcher before heavy reasoning kicks in.
    """
    
    def __init__(self, reasoning_engine):
        self.reasoning = reasoning_engine
        
        # Predefined fast-routes for common intents without needing the LLM
        self.fast_routes = {
            "image_generation": ["generate an image", "create an image", "draw a", "generate a picture", "show me a picture of"],
            "file_operation": ["create a file", "read file", "write to file", "save this as", "delete file"],
            "system_status": ["how much ram", "vram usage", "system status", "gpu status"],
        }
        
    def route(self, user_prompt: str, model_source: str = "local") -> dict:
        """
        Determines the intent of the user.
        Returns a dictionary with 'primary_intent' and 'confidence'.
        """
        prompt_lower = user_prompt.lower()
        
        # 1. Fast Heuristics Match
        for intent, triggers in self.fast_routes.items():
            if any(trigger in prompt_lower for trigger in triggers):
                return {"primary_intent": intent, "confidence": 0.95, "method": "heuristic"}
                
        # 2. LLM Intent Classification (if heuristics fail)
        system_prompt = (
            "You are an Intent Router for an AI Agent. "
            "Given the user's request, classify it into EXACTLY ONE of the following intents:\n"
            "- 'vision': analyzing an uploaded image, PDF, or drawing\n"
            "- 'file_operation': modifying, reading, or creating local files\n"
            "- 'image_generation': generating new images\n"
            "- 'complex_task': requires multi-step planning and tool usage\n"
            "- 'general_chat': simple questions, greetings, or explanations\n"
            "\nOutput ONLY a JSON dictionary with keys 'primary_intent' (string) and 'confidence' (float between 0.0 and 1.0). "
            "Do not output any markdown formatting."
        )
        
        try:
            # We call the reasoning engine to classify the intent
            response = self.reasoning.generate_draft(
                question=f"User Request: {user_prompt}",
                context={"task": "intent_classification", "system_prompt": system_prompt},
                history=[],
                mode="chat",
                temperature=0.1, # Low temperature for consistent classification
                model_source=model_source
            )
            
            answer = response.get("draft_answer", "").strip()
            
            # Clean reasoning tags and markdown
            answer = re.sub(r'<thought>.*?</thought>', '', answer, flags=re.DOTALL).strip()
            answer = re.sub(r'```json|```', '', answer).strip()
            
            # Sometimes models return JSON with a prefix, try to extract just the JSON
            if "{" in answer and "}" in answer:
                answer = answer[answer.find("{"):answer.rfind("}")+1]
                
            intent_data = json.loads(answer)
            intent_data["method"] = "llm"
            return intent_data
            
        except Exception as e:
            raw_ans = response.get("draft_answer", "") if 'response' in locals() else ""
            print(f"[IntentRouter] Failed to parse LLM intent: {e}")
            print(f"[IntentRouter] Raw answer was: {repr(raw_ans)}")
            # Fallback to general chat
            return {"primary_intent": "general_chat", "confidence": 0.5, "method": "fallback"}
