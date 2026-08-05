from typing import List, Dict, Any

class ActionExecutor:
    """
    Executes a sequence of planned steps by invoking the appropriate tools/skills.
    """
    def __init__(self, reasoning_engine, skill_memory):
        self.reasoning = reasoning_engine
        self.skill_memory = skill_memory
        
        # A dictionary mapping skill names to their python handler functions
        self.skill_handlers = {
            "reason": self._handle_reasoning,
        }
        
    def register_handler(self, skill_name: str, handler_func):
        """Registers a python function to execute a specific skill."""
        self.skill_handlers[skill_name] = handler_func
        
    def execute_plan(self, plan: List[Dict[str, Any]], active_memory, model_source: str = "local") -> str:
        """
        Executes the plan step by step.
        Returns the final synthesized answer.
        """
        print(f"[Executor] Starting execution of {len(plan)} steps.")
        
        execution_log = []
        final_result = ""
        
        for step in plan:
            action = step.get("action")
            params = step.get("parameters", {})
            desc = step.get("description", "")
            
            print(f"[Executor] Executing Step {step.get('step_id', '?')}: {action} - {desc}")
            
            try:
                if action in self.skill_handlers:
                    result = self.skill_handlers[action](params, active_memory)
                else:
                    # Fallback if there is no hardcoded python handler for the skill
                    # The reasoning engine will try to simulate the action
                    result = self._handle_unknown_skill(action, params, active_memory, model_source)
                    
                execution_log.append(f"Step {step.get('step_id')}: {action} -> {result}")
                final_result = str(result)
                
            except Exception as e:
                error_msg = f"Error executing {action}: {e}"
                print(f"[Executor] {error_msg}")
                execution_log.append(error_msg)
                final_result = error_msg
                break # Stop execution on failure
                
        # If there were multiple steps, we summarize the execution log
        if len(plan) > 1:
            print("[Executor] Synthesizing final answer...")
            summary_prompt = "Synthesize the final answer based on the following execution log:\n" + "\n".join(execution_log)
            summary_res = self.reasoning.generate_draft(
                question=summary_prompt,
                context=active_memory.get_context(),
                history=[],
                mode="chat",
                temperature=0.3,
                model_source=model_source
            )
            final_result = summary_res.get("draft_answer", final_result)
            
        return final_result
        
    def _handle_reasoning(self, params: dict, active_memory) -> str:
        """A built-in skill that just calls the reasoning engine."""
        prompt = params.get("prompt", "Analyze the current context.")
        res = self.reasoning.generate_draft(
            question=prompt,
            context=active_memory.get_context(),
            history=active_memory.get_recent_messages(limit=3),
            mode="chat",
            temperature=0.7,
            model_source="local"
        )
        return res.get("draft_answer", "")
        
    def _handle_unknown_skill(self, action: str, params: dict, active_memory, model_source: str) -> str:
        """Simulates execution of a skill that doesn't have a direct Python handler yet."""
        prompt = f"Simulate the execution of the skill '{action}' with parameters {params}. Output only the result."
        res = self.reasoning.generate_draft(
            question=prompt,
            context=active_memory.get_context(),
            history=[],
            mode="chat",
            temperature=0.1,
            model_source=model_source
        )
        return res.get("draft_answer", f"Simulated {action} execution.")
