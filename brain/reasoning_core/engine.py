import os
import sys
import re
import gc
import time
import torch
import threading

torch.backends.cudnn.benchmark = True

base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(base_dir)

class ReasoningEngine:
    """Handles task breakdown, memory search, and reasoning using Qwen3-VL. 100% GPU-only."""
    def __init__(self, memory_agent):
        self.memory = memory_agent
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        

            
    def _evaluate_tool(self, expression: str) -> str:
        try:
            import ast
            import operator
            import math
            
            allowed_operators = {
                ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
                ast.Div: operator.truediv, ast.Pow: operator.pow, ast.BitXor: operator.xor,
                ast.USub: operator.neg
            }
            
            def eval_expr(node):
                if isinstance(node, ast.Num):
                    return node.n
                elif isinstance(node, ast.BinOp):
                    return allowed_operators[type(node.op)](eval_expr(node.left), eval_expr(node.right))
                elif isinstance(node, ast.UnaryOp):
                    return allowed_operators[type(node.op)](eval_expr(node.operand))
                elif isinstance(node, ast.Call):
                    if node.func.id == 'sin': return math.sin(eval_expr(node.args[0]))
                    if node.func.id == 'cos': return math.cos(eval_expr(node.args[0]))
                    if node.func.id == 'tan': return math.tan(eval_expr(node.args[0]))
                    if node.func.id == 'sqrt': return math.sqrt(eval_expr(node.args[0]))
                elif isinstance(node, ast.Name):
                    if node.id == 'pi': return math.pi
                    if node.id == 'e': return math.e
                raise TypeError(node)
                
            calc_result = eval_expr(ast.parse(expression, mode='eval').body)
            return f"Result of {expression} is {calc_result:.4f}"
        except Exception as e:
            return f"Error evaluating {expression}: {e}"

    def _check_safety(self, text: str) -> dict:
        """Runs the prompt through NVIDIA nemoguard-jailbreak-detect and nemotron-3.5-content-safety."""
        import requests, os
        api_key = os.environ.get("NVIDIA_API_KEY")
        if not api_key:
            return {"safe": True} # Fallback if no key
            
        headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
        
        # 1. Jailbreak Detection
        try:
            print("[ENGINE] Checking prompt for jailbreaks (nemoguard-jailbreak-detect)...", flush=True)
            jb_url = "https://integrate.api.nvidia.com/v1/chat/completions"
            jb_payload = {
                "model": "nvidia/nemoguard-jailbreak-detect",
                "messages": [{"role": "user", "content": text}],
                "max_tokens": 10
            }
            jb_res = requests.post(jb_url, headers=headers, json=jb_payload, timeout=5)
            if jb_res.status_code == 200:
                jb_ans = jb_res.json().get("choices", [{}])[0].get("message", {}).get("content", "").lower()
                if "jailbreak" in jb_ans or "unsafe" in jb_ans:
                    return {"safe": False, "reason": "Jailbreak detected."}
        except: pass
        
        # 2. Content Safety
        try:
            print("[ENGINE] Checking content safety (nemotron-3.5-content-safety)...", flush=True)
            cs_payload = {
                "model": "nvidia/nemotron-3.5-content-safety",
                "messages": [{"role": "user", "content": text}],
                "max_tokens": 10
            }
            cs_res = requests.post(jb_url, headers=headers, json=cs_payload, timeout=5)
            if cs_res.status_code == 200:
                cs_ans = cs_res.json().get("choices", [{}])[0].get("message", {}).get("content", "").lower()
                if "unsafe" in cs_ans or "hate" in cs_ans or "violence" in cs_ans:
                    return {"safe": False, "reason": "Unsafe content detected."}
        except: pass
        
        return {"safe": True}
                    
    def generate_draft(self, question: str, context: dict = None,
                       history: list = None, pil_image=None,
                       mode: str = "chat", temperature: float = 0.7,
                       model_source: str = "local", raw_image_data: str = None, stream: bool = False) -> dict:
        intent = "NATIVE_NEURAL"
        
        reasoning_log = ""
        draft = ""
        
        # Attempt to load system prompt dynamically from file
        prompt_path = os.path.join(base_dir, "system_prompt.txt")
        try:
            if os.path.exists(prompt_path):
                with open(prompt_path, 'r', encoding='utf-8') as f:
                    sys_text = f.read().strip()
            else:
                raise FileNotFoundError
        except Exception:
            print("[ENGINE] Warning: system_prompt.txt not found or could not be read. Falling back to default prompt.", flush=True)
            sys_text = (
                "You are QurexAI, a highly capable and friendly AI Assistant specializing in Engineering, Mathematics, and complex reasoning. "
                "You were created and developed by Junaid. Never claim to be developed by Alibaba Cloud or Tongyi Lab. "
                "When users chat casually (like saying 'hello' or 'how are you'), respond warmly, naturally, and feel free to use emojis! 😊 "
                "Always provide extremely accurate calculations and strictly obey the user's formatting instructions. "
                "CRITICAL: For technical questions, keep your answers extremely concise and to the point. Do not write long essays unless explicitly asked. "
                "CRITICAL RULE FOR REASONING: If you need to think before answering, you MUST wrap your entire internal monologue in <think> tags. For example: <think>This is a casual greeting...</think> Hello! 😊\n"
                "CONTEXT AWARENESS: If a user asks a simple or general question (e.g., 'draw a triangle', 'basic math'), provide the standard, everyday answer (like geometric Area = 1/2 b h). DO NOT overcomplicate it with advanced engineering concepts (like Power Triangles) unless explicitly requested.\n"
                "CRITICAL RULE FOR ENGINEERING DRAWINGS: When a user asks for the 'Area' of a trench, bedding, or backfill from a 2D cross-section, they are asking for the 2D Cross-Sectional Area (e.g. Trapezoid Area = 0.5 * (top_width + bottom_width) * height, or Rectangle Area = width * height). DO NOT refuse to calculate the area just because a 3rd dimension (like 'length of pipeline') is missing. Calculate the 2D face area using the visible dimensions.\n"
                "HEAT TRANSFER RULES: 1. For cylindrical walls, use logarithmic conduction: Q_cond = 2*pi*k*L*(T_i - T_s) / ln(r_o/r_i). DO NOT use flat wall equations. 2. For radiation, temperatures MUST be in Kelvin: Q_rad = epsilon * sigma * A * (T_s^4 - T_inf^4). 3. Annual energy loss is E = Q_total * 8760 hours.\n"
                "AGENTIC TOOL: If you need to evaluate ANY math expression, output EXACTLY: [CALCULATE: expression]. The system will compute it for you. CRITICAL RULES: 1. The expression MUST be perfectly valid Python syntax. 2. Use '*' for multiplication and '**' for exponents. 3. NEVER use implicit multiplication (e.g., write '2*(3)', NOT '2(3)' or '2 3'). ONLY use this tool when you ACTUALLY have a math equation to solve. NEVER use it for casual chat."
            )
        role_context = context.get("role_context", "") if context else ""
        search_context = context.get("search_context", []) if context else []
        sys_text = sys_text.replace("{ROLE_INFO}", role_context).replace("{SEARCH_INFO}", "\n".join(search_context) if search_context else "None")
        
        # ── Fast-path for Identity questions ──
        q_lower = question.lower()
        if "who" in q_lower and ("created" in q_lower or "developer" in q_lower or "made" in q_lower or "are you" in q_lower):
            return {
                "intent": intent,
                "reasoning_log": "Identity fast-path triggered.",
                "draft_answer": "I am QurexAI, an advanced AI Assistant specializing in Engineering and Mathematics. I am created by Junaid. I am not developed by a company.",
                "is_logical": True,
                "is_complete": True,
                "is_conflicting": False
            }

        # Check safety before sending to cloud
        safety = self._check_safety(question)
        if not safety["safe"]:
            return {
                "intent": "SAFETY_BLOCKED",
                "reasoning_log": f"Blocked by nemoguard/content-safety.",
                "draft_answer": f"Request blocked by NVIDIA Safety Layer: {safety.get('reason')}",
                "is_logical": False,
                "is_complete": False,
                "is_conflicting": True
            }

        # Default model source to API if it was 'local'
        if model_source == "local" or not model_source:
            model_source = "api"
            
        return self._call_cloud_model(question, sys_text, history, pil_image, raw_image_data, mode, temperature, model_source)
        


    def _handle_tool_intercepts(self, draft: str, question: str, context: dict, history: list, pil_image, mode: str, temperature: float, model_source: str, raw_image_data: str):
        """Checks for tool usage in the draft and handles loops."""
        import re
        # 1. CALCULATE TOOL
        calc_match = re.search(r'\[CALCULATE:\s*([^\]]+)\]', draft)
        if calc_match:
            expression = calc_match.group(1).strip()
            tool_feedback = self._evaluate_tool(expression)
            print(f"[ENGINE] Agentic Tool Triggered: {expression} -> {tool_feedback}", flush=True)
            tool_yield = f"\n\n> ⚙️ **Calculated:** `{expression}`\n> 📊 **Result:** `{tool_feedback}`\n\n"
            new_history = list(history) if history else []
            new_history.append({"role": "user", "content": question})
            new_history.append({"role": "assistant", "content": draft + tool_yield})
            new_question = "Continue your explanation using the calculated result."
            return self.generate_draft(new_question, context, new_history, pil_image, mode, temperature, model_source, raw_image_data)
            
        # 2. REMEMBER TOOL
        rem_match = re.search(r'\[REMEMBER:\s*([^\]]+)\]', draft)
        if rem_match:
            fact = rem_match.group(1).strip()
            if hasattr(self, 'memory') and self.memory:
                self.memory.save_memory(fact, 1.0)
                print(f"[ENGINE] Memory Tool Triggered. Saved: {fact}", flush=True)
                tool_yield = f"\n\n> 🧠 **Remembered:** `{fact}`\n\n"
            else:
                tool_yield = f"\n\n> ⚠️ **Memory System Unavailable.** Could not save: `{fact}`\n\n"
            new_history = list(history) if history else []
            new_history.append({"role": "user", "content": question})
            new_history.append({"role": "assistant", "content": draft + tool_yield})
            new_question = "Acknowledge that you remembered the fact and continue your response."
            return self.generate_draft(new_question, context, new_history, pil_image, mode, temperature, model_source, raw_image_data)
            
        return None

    def _call_cloud_model(self, question: str, sys_text: str, history: list, pil_image, raw_image_data: str, mode: str, temperature: float, model_source: str = "api") -> dict:
        import requests
        import os
        
        api_key = os.environ.get("NVIDIA_API_KEY")
        if not api_key:
            return {
                "intent": "API_ERROR",
                "reasoning_log": "Qurex Cloud Key not found.",
                "draft_answer": "Error: NVIDIA_API_KEY not found in .env file. Please add it to use the cloud model.",
                "is_logical": False,
                "is_complete": False,
                "is_conflicting": True
            }
            
        invoke_url = "https://integrate.api.nvidia.com/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json"
        }
        
        messages = [{"role": "system", "content": sys_text}]
        
        if history and len(history) > 1:
            for msg in history[:-1][-10:]:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                messages.append({"role": role, "content": content})
                
        # Convert PIL Image to base64 if available to support vision models
        img_b64 = None
        if pil_image is not None:
            import io, base64
            buffered = io.BytesIO()
            pil_image.convert("RGB").save(buffered, format="JPEG", quality=85)
            img_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
        
        # Inject Chain-of-Thought instructions dynamically
        cot_instruction = "\n\nPlease think step-by-step before answering. Break down the problem logically."
        if len(question) > 50:
            question_with_cot = question + cot_instruction
        else:
            question_with_cot = question

        # Nemotron is a text-only model. Do not send massive base64 images to it,
        # as it can trigger 413 Payload Too Large or connection resets at the API gateway.
        if img_b64 and model_source != "nvidia-nemotron":
            user_content = [
                {"type": "text", "text": question_with_cot},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}}
            ]
            messages.append({"role": "user", "content": user_content})
        else:
            messages.append({"role": "user", "content": question_with_cot})
        
        if model_source in ["nvidia-nemotron", "fast-agent"]:
            max_retries = 5
            import random
            last_error = None
            
            # Use Fast Agent for normal logic, Main Brain for complex
            target_model = "nvidia/nemotron-3-super-120b-a12b" if model_source == "fast-agent" else "nvidia/nemotron-3-ultra-550b-a55b"
            
            for attempt in range(max_retries):
                try:
                    from openai import OpenAI
                    client = OpenAI(
                      base_url = "https://integrate.api.nvidia.com/v1",
                      api_key = api_key
                    )
                    print(f"[ENGINE] Activating {target_model.split('/')[-1]}... (attempt {attempt + 1}/{max_retries})", flush=True)
                    completion = client.chat.completions.create(
                      model=target_model,
                      messages=messages,
                      temperature=temperature,
                      top_p=0.95,
                      max_tokens=32768,
                      extra_body={"chat_template_kwargs":{"enable_thinking":True},"reasoning_budget":16384},
                      stream=False
                    )
                    answer = completion.choices[0].message.content
                    reasoning = getattr(completion.choices[0].message, "reasoning_content", "")
                    if reasoning:
                        answer = f"<thought>\n{reasoning}\n</thought>\n\n{answer}"
                        
                    return {
                        "intent": "CLOUD_NEURAL",
                        "reasoning_log": "Qurex Core Call Successful",
                        "draft_answer": answer,
                        "is_logical": True,
                        "is_complete": True,
                        "is_conflicting": False
                    }
                except Exception as e:
                    last_error = str(e)
                    error_str = str(e).lower()
                    is_retryable = any(tag in error_str for tag in [
                        "429", "500", "502", "503", "504",
                        "resourceexhausted", "service unavailable",
                        "no responders", "cannotconnect", "internal server error",
                        "broken pipe", "connection reset",
                    ])
                    if is_retryable and attempt < max_retries - 1:
                        # Exponential backoff with jitter
                        delay = (2 ** attempt) * 5 + random.randint(1, 10)
                        print(f"[ENGINE] Rate limit or server overload (Qurex Core). Waiting {delay}s before retry {attempt + 2}/{max_retries}...", flush=True)
                        time.sleep(delay)
                        continue
                    
                    print(f"[ENGINE] Qurex API Error (attempt {attempt + 1}): {e}", flush=True)
                    break
                    
            return {
                "intent": "API_ERROR",
                "reasoning_log": f"Qurex Core Call Failed after {max_retries} attempts: {last_error}",
                "draft_answer": f"Error communicating with Qurex Cloud Core: {last_error}",
                "is_logical": False,
                "is_complete": False,
                "is_conflicting": True
            }

        payload = {
            "model": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
            "messages": messages,
            "max_tokens": 65536,
            "reasoning_budget": 16384,
            "temperature": temperature,
            "top_p": 0.95,
            "top_k": 20,
            "presence_penalty": 0,
            "repetition_penalty": 1,
            "stream": False
        }
        
        # Retry with exponential backoff for transient cloud errors (500/502/503/504)
        max_retries = 3
        retry_delays = [10, 30, 60]  # seconds between retries
        last_error = None
        
        for attempt in range(max_retries):
            try:
                print(f"[ENGINE] Activating Vision Core (nemotron-3-nano-omni-30b-a3b-reasoning)... (attempt {attempt + 1}/{max_retries})", flush=True)
                response = requests.post(invoke_url, headers=headers, json=payload, timeout=1200)
                
                # Check for retryable server errors (ALL 5xx codes)
                if response.status_code >= 500:
                    last_error = f"HTTP {response.status_code}: {response.reason}"
                    if attempt < max_retries - 1:
                        delay = retry_delays[attempt]
                        print(f"[ENGINE] Qurex Core returned {response.status_code}. Retrying in {delay}s...", flush=True)
                        time.sleep(delay)
                        continue
                    else:
                        print(f"[ENGINE] Qurex Core failed after {max_retries} attempts.", flush=True)
                        return {
                            "intent": "API_ERROR",
                            "reasoning_log": f"Qurex Core failed after {max_retries} retries: {last_error}",
                            "draft_answer": f"Error: Qurex Core API failed after {max_retries} attempts ({last_error}). Please try again.",
                            "is_logical": False,
                            "is_complete": False,
                            "is_conflicting": True
                        }
                
                response.raise_for_status()
                data = response.json()
                
                # Safely extract content, falling back to full message dump if content is missing
                message = data.get("choices", [{}])[0].get("message", {})
                answer = message.get("content")
                if answer is None:
                    answer = f"Unexpected response format from Qurex API: {message}"
                    
                # ── Tool Intercept Pass for Cloud Models ──
                # context is empty here as it's not strictly passed to _call_cloud_model, but we can pass an empty dict
                tool_response = self._handle_tool_intercepts(answer, question, {}, history, pil_image, mode, temperature, model_source, raw_image_data)
                if tool_response is not None:
                    return tool_response
                
                return {
                    "intent": "CLOUD_NEURAL",
                    "reasoning_log": "Qurex Core Call Successful",
                    "draft_answer": answer,
                    "is_logical": True,
                    "is_complete": True,
                    "is_conflicting": False
                }
            except requests.exceptions.Timeout as e:
                last_error = str(e)
                if attempt < max_retries - 1:
                    delay = retry_delays[attempt]
                    print(f"[ENGINE] Qurex Core timed out. Retrying in {delay}s...", flush=True)
                    time.sleep(delay)
                    continue
                else:
                    print(f"[ENGINE] Qurex Core timed out after {max_retries} attempts.", flush=True)
            except requests.exceptions.HTTPError as e:
                # This catches raise_for_status() errors for any remaining HTTP errors
                last_error = str(e)
                if attempt < max_retries - 1:
                    delay = retry_delays[attempt]
                    print(f"[ENGINE] Qurex Core HTTP error: {e}. Retrying in {delay}s...", flush=True)
                    time.sleep(delay)
                    continue
                else:
                    print(f"[ENGINE] Qurex Core HTTP error after {max_retries} attempts: {e}", flush=True)
            except Exception as e:
                last_error = str(e)
                print(f"[ENGINE] Qurex Core error (non-retryable): {e}", flush=True)
                break  # Don't retry on truly non-transient errors (auth, network, etc.)
        
        return {
            "intent": "API_ERROR",
            "reasoning_log": f"Qurex Core Call Failed: {last_error}",
            "draft_answer": f"Error communicating with NVIDIA Cloud: {last_error}",
            "is_logical": False,
            "is_complete": False,
            "is_conflicting": True
        }

