import json
import re
from typing import List, Dict, Any

class TaskPlanner:
    """
    Takes a complex user request and breaks it down into a sequence of actionable steps.
    """
    
    def __init__(self, reasoning_engine, skill_memory):
        self.reasoning = reasoning_engine
        self.skill_memory = skill_memory
        
    def generate_plan(self, user_prompt: str, model_source: str = "local") -> List[Dict[str, Any]]:
        """
        Creates an execution plan based on the user's prompt and available skills.
        Returns a list of steps.
        """
        available_skills = self.skill_memory.get_all_skills()
        
        # Format the skills for the LLM
        skills_context = "Available Skills:\n"
        for skill in available_skills:
            skills_context += f"- {skill['name']}: {skill['description']}. Parameters: {json.dumps(skill.get('parameters', {}))}\n"
            
        system_prompt = (
            "You are the Planning Core of an AI Agent. "
            "Your job is to break down the user's complex request into a logical sequence of steps.\n\n"
            f"{skills_context}\n"
            "Output ONLY a JSON array of steps. Each step must be a dictionary with:\n"
            "- 'step_id': an integer\n"
            "- 'action': the name of the skill to use (must be from Available Skills, or 'reason' for internal thinking)\n"
            "- 'parameters': a dictionary of arguments to pass to the skill\n"
            "- 'description': a brief explanation of what this step does\n"
            "\nDo not output any markdown formatting or introductory text. Just the JSON array."
        )
        
        try:
            response = self.reasoning.generate_draft(
                question=f"User Request: {user_prompt}",
                context={"task": "task_planning", "system_prompt": system_prompt},
                history=[],
                mode="chat",
                temperature=0.2,
                model_source=model_source
            )
            
            answer = response.get("draft_answer", "").strip()
            answer = re.sub(r'<thought>.*?</thought>', '', answer, flags=re.DOTALL).strip()
            answer = re.sub(r'```json|```', '', answer).strip()
            
            if "[" in answer and "]" in answer:
                answer = answer[answer.find("["):answer.rfind("]")+1]
            
            plan = json.loads(answer)
            if not isinstance(plan, list):
                plan = [plan]
                
            return plan
            
        except Exception as e:
            print(f"[TaskPlanner] Failed to generate plan: {e}")
            return [{"step_id": 1, "action": "reason", "parameters": {"prompt": user_prompt}, "description": "Fallback reasoning step due to planning failure."}]
