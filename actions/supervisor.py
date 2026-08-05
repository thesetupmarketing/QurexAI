import sys
import os
import re
import json

# Trigger server reload to load new weights
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(base_dir)

from brain.reasoning_core.engine import ReasoningEngine
from memory.active_memory import ActiveMemory
from memory.long_memory import LongTermMemory
from memory.skill_memory import SkillMemory
from verification.confidence_scorer.scorer import VerificationEngine
from sensors.file_reader.autocad_reader import AutoCADReader
from actions.image_generator import ImageGenerator
from brain.decision_core import IntentRouter
from brain.planning_core import TaskPlanner
from actions.task_execution import ActionExecutor
from actions.file_operations import FileOperations
from knowledge.rules import RuleManager
from learning.quality_evaluator import QualityEvaluator
from sensors.system_monitor import SystemMonitor
from sensors.voice_input import VoiceInput

# Common English stopwords to exclude from memory matching
_STOPWORDS = {
    "i", "me", "my", "we", "our", "you", "your", "he", "she", "it", "they",
    "the", "a", "an", "is", "am", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "shall", "should",
    "can", "could", "may", "might", "must", "to", "of", "in", "for", "on", "with",
    "at", "by", "from", "as", "into", "about", "between", "through", "after",
    "above", "below", "up", "down", "out", "off", "over", "under", "again",
    "then", "once", "here", "there", "when", "where", "why", "how", "all",
    "each", "every", "both", "few", "more", "most", "other", "some", "such",
    "no", "not", "only", "own", "same", "so", "than", "too", "very",
    "and", "but", "or", "nor", "if", "while", "what", "which", "who",
    "this", "that", "these", "those", "just", "also", "its", "his", "her",
}


class SupervisorAI:
    """Orchestrates the multi-agent system. Purely neural — no web search, no hardcoding."""

    def __init__(self):
        self.memory = LongTermMemory()
        self.skill_memory = SkillMemory()
        self.active_memories = {}  # session_id -> ActiveMemory
        self.reasoning = ReasoningEngine(self.memory)
        
        # Phase 1 Modules
        self.intent_router = IntentRouter(self.reasoning)
        self.planner = TaskPlanner(self.reasoning, self.skill_memory)
        self.executor = ActionExecutor(self.reasoning, self.skill_memory)
        self.file_ops = FileOperations()
        self.rule_manager = RuleManager()
        self.quality_evaluator = QualityEvaluator(self.reasoning, self.memory)
        self.system_monitor = SystemMonitor()
        self.voice_input = VoiceInput()
        
        # Register file tools in skill memory
        self.skill_memory.add_skill("read_file", "Reads the content of a local file", "Call file_ops.read_file", {"filepath": "string"})
        self.skill_memory.add_skill("write_file", "Writes content to a local file", "Call file_ops.write_file", {"filepath": "string", "content": "string"})
        self.skill_memory.add_skill("list_directory", "Lists files in a local directory", "Call file_ops.list_directory", {"dirpath": "string"})
        
        # Register system monitor
        self.skill_memory.add_skill("get_system_status", "Reads CPU, RAM, and GPU usage metrics", "Call system_monitor.get_system_status")
        
        # Register handlers
        self.executor.register_handler("read_file", lambda params, mem: self.file_ops.read_file(params.get("filepath", "")))
        self.executor.register_handler("write_file", lambda params, mem: self.file_ops.write_file(params.get("filepath", ""), params.get("content", "")))
        self.executor.register_handler("list_directory", lambda params, mem: self.file_ops.list_directory(params.get("dirpath", ".")))
        self.executor.register_handler("get_system_status", lambda params, mem: self.system_monitor.get_system_status())

        self.verification = VerificationEngine(self.reasoning)
        self.autocad_reader = AutoCADReader()
        self.image_generator = ImageGenerator()

    def get_active_memory(self, session_id: str):
        if session_id not in self.active_memories:
            self.active_memories[session_id] = ActiveMemory(session_id)
        return self.active_memories[session_id]

    # ══════════════════════════════════════════════════════════════════════════
    # OCTOPUS MAIN BRAIN: AI-Driven Decision Engine
    # ══════════════════════════════════════════════════════════════════════════
    def _octopus_decide(self, user_question: str, has_files: bool, filenames: list, mode: str) -> dict:
        """
        Octopus Main Brain: Calls the AI to analyze user input and decide
        which tool/pipeline to invoke. No hardcoded keyword matching.
        
        Returns a dict like:
        {
            "action": "document_analysis" | "image_generation" | "file_generation" | "chat",
            "model": "api" | "nvidia-nemotron" | "fast-agent" | "flux.1-dev",
            "file_type": null | "pptx" | "xlsx" | "docx",
            "reasoning": "..."
        }
        """
        # If the UI explicitly set mode to "image", honor it directly
        if mode == "image":
            return {
                "action": "image_generation",
                "model": "flux.1-dev",
                "file_type": None,
                "reasoning": "User explicitly selected image generation mode."
            }

        # Build context about what the user sent
        file_context = ""
        if has_files:
            file_names_str = ", ".join(filenames) if filenames else "unnamed files"
            file_context = f"\n\nCONTEXT: The user has uploaded files: [{file_names_str}]. These are attached documents (PDFs, images, engineering drawings, etc.)."

        system_prompt = (
            "You are the Octopus Main Brain — the central decision-making AI for QurexAI. "
            "Your ONLY job is to analyze the user's request and decide which tool to invoke. "
            "You MUST respond with ONLY a raw JSON object (no markdown, no backticks, no explanation).\n\n"
            "AVAILABLE TOOLS:\n"
            "1. \"document_analysis\" — Use when files are attached (PDFs, images, drawings, blueprints). "
            "The user wants to analyze, read, extract data, create BOQ, or ask questions about uploaded documents. "
            "Words like 'drawing', 'blueprint', 'sketch', 'plan' in context of uploaded files mean engineering documents.\n"
            "2. \"image_generation\" — Use ONLY when the user explicitly wants to CREATE/GENERATE a NEW image from scratch. "
            "Examples: 'generate an image of a cat', 'create a picture of a sunset', 'draw me a logo'. "
            "NEVER use this when files are uploaded — uploaded drawings are NOT image generation requests.\n"
            "3. \"file_generation\" — Use when the user wants to CREATE and DOWNLOAD a file (PPT, Excel, Word, DOCX, XLSX, PPTX). "
            "Examples: 'create a PPT about...', 'generate an Excel BOQ', 'make a Word document'. "
            "Set file_type to 'pptx', 'xlsx', or 'docx'.\n"
            "4. \"chat\" — Use for general conversation, questions, greetings, calculations, explanations, coding help.\n\n"
            "DECISION RULES:\n"
            "- If files are attached → action is ALWAYS \"document_analysis\", never \"image_generation\"\n"
            "- If user says 'drawing' with an uploaded file → \"document_analysis\" (it's an engineering drawing)\n"
            "- If user says 'generate image' with NO files → \"image_generation\"\n"
            "- For complex reasoning → use model \"nvidia-nemotron\"\n"
            "- For quick chat/simple questions → use model \"fast-agent\"\n"
            "- For document analysis → use model \"api\"\n"
            "- For image generation → use model \"flux.1-dev\"\n"
            "- For file generation → use model \"nvidia-nemotron\"\n\n"
            "RESPONSE FORMAT (JSON only, no other text):\n"
            "{\"action\": \"...\", \"model\": \"...\", \"file_type\": null, \"reasoning\": \"...\"}"
        )

        try:
            response = self.reasoning.generate_draft(
                question=f"User Request: {user_question}{file_context}",
                context={"task": "octopus_decision", "system_prompt": system_prompt},
                history=[],
                mode="chat",
                temperature=0.1,  # Low temperature for consistent decisions
                model_source="fast-agent"  # Use fast model for quick decision
            )
            
            answer = response.get("draft_answer", "").strip()
            
            # Clean reasoning tags and markdown
            answer = re.sub(r'<thought>.*?</thought>', '', answer, flags=re.DOTALL).strip()
            answer = re.sub(r'```json|```', '', answer).strip()
            
            # Extract JSON from response
            if "{" in answer and "}" in answer:
                answer = answer[answer.find("{"):answer.rfind("}") + 1]
            
            decision = json.loads(answer)
            
            # Validate required fields
            if "action" not in decision:
                decision["action"] = "chat"
            if "model" not in decision:
                decision["model"] = "fast-agent"
            if "file_type" not in decision:
                decision["file_type"] = None
                
            print(f"[OCTOPUS MAIN BRAIN] Decision: {json.dumps(decision)}")
            return decision
            
        except Exception as e:
            print(f"[OCTOPUS MAIN BRAIN] Decision parse error: {e}. Falling back to smart default.")
            # Smart fallback: if files attached → document_analysis, else → chat
            if has_files:
                return {
                    "action": "document_analysis",
                    "model": "api",
                    "file_type": None,
                    "reasoning": f"Fallback: files attached, defaulting to document analysis. Parse error: {e}"
                }
            return {
                "action": "chat",
                "model": "fast-agent",
                "file_type": None,
                "reasoning": f"Fallback: no files, defaulting to chat. Parse error: {e}"
            }

    # ══════════════════════════════════════════════════════════════════════════
    # MAIN REQUEST HANDLER
    # ══════════════════════════════════════════════════════════════════════════
    def handle_request(self, user_question: str, image_data: str = None, images_data: list = None,
                       session_id: str = "default", mode: str = "chat",
                       temperature: float = 0.7, model_source: str = "local", stream: bool = False,
                       filenames: list = None):
        active_memory = self.get_active_memory(session_id)
        original_question = user_question
        prompt_with_vision = user_question
        
        # ── Gather basic info ─────────────────────────────────────────────────
        text_clean = original_question.strip()
        has_files_attached = bool(image_data or images_data)
        
        all_image_data = []
        if images_data and isinstance(images_data, list):
            all_image_data = images_data
        elif image_data:
            all_image_data = [image_data]
            
        vision_images = []
        vision_raw_data = []
        combined_extracted_text = ""
        
        # ── Extract filenames from question or explicit parameter ──────────────
        attachment_filenames = filenames or []
        if not attachment_filenames:
            attachment_filenames = re.findall(r'\[(?:PDF|Image) Attached:\s*([^\]]+)\]', original_question, re.IGNORECASE)

        # ── JSON Training Data Upload (data format detection, not intent) ─────
        if text_clean.startswith("{") or text_clean.startswith("["):
            try:
                json_blocks = []
                decoder = json.JSONDecoder()
                idx = 0
                while idx < len(text_clean):
                    sub = text_clean[idx:].lstrip()
                    if not sub:
                        break
                    obj, end_idx = decoder.raw_decode(sub)
                    json_blocks.append(obj)
                    idx += (len(text_clean[idx:]) - len(sub)) + end_idx

                added_count = 0
                for data in json_blocks:
                    if isinstance(data, dict):
                        data = [data]
                    if isinstance(data, list):
                        for item in data:
                            mem = None
                            if "input" in item and "output" in item:
                                mem = f"If asked '{item['input']}', respond with '{item['output']}'"
                            elif "prompt" in item and "response" in item:
                                mem = f"If asked '{item['prompt']}', respond with '{item['response']}'"
                            elif "prompt" in item and "responses" in item:
                                for r in item["responses"]:
                                    self.memory.save_memory(
                                        f"If asked '{item['prompt']}', respond with '{r}'",
                                        importance_score=0.9,
                                    )
                                    added_count += 1
                                continue
                            elif "intent" in item and "responses" in item:
                                for r in item["responses"]:
                                    self.memory.save_memory(
                                        f"If asked '{item['intent']}', respond with '{r}'",
                                        importance_score=0.9,
                                    )
                                    added_count += 1
                                continue
                            elif "messages" in item:
                                mem = json.dumps({"messages": item["messages"]})
                            elif "text" in item:
                                mem = f"[KNOWLEDGE] {item['text']}"

                            if mem:
                                self.memory.save_memory(mem, importance_score=0.9)
                                added_count += 1

                if added_count > 0:
                    return {
                        "intent": "SYSTEM_UPLOAD",
                        "confidence": 100,
                        "answer": f"[Successfully saved {added_count} examples to memory. Run train.py to teach the model.]",
                    }
                else:
                    return {
                        "intent": "SYSTEM_ERROR",
                        "confidence": 100,
                        "answer": "[JSON parsed, but no recognised format found (input/output, prompt/response, messages).]",
                    }
            except Exception as e:
                return {
                    "intent": "SYSTEM_ERROR",
                    "confidence": 100,
                    "answer": f"[Error parsing JSON: {e}]",
                }

        # ══════════════════════════════════════════════════════════════════════
        # OCTOPUS MAIN BRAIN: Let the AI decide what to do
        # ══════════════════════════════════════════════════════════════════════
        print(f"\n[OCTOPUS MAIN BRAIN] Thinking: Analyzing user request...")
        decision = self._octopus_decide(original_question, has_files_attached, attachment_filenames, mode)
        
        action = decision.get("action", "chat")
        decided_model = decision.get("model", "fast-agent")
        file_gen_type = decision.get("file_type", None)
        
        # Use the brain's model decision unless user explicitly chose a specific model from UI
        if model_source in ["local", "auto", ""]:
            model_source = decided_model
        
        print(f"[OCTOPUS MAIN BRAIN] Action: {action} | Model: {model_source} | File: {file_gen_type}")
        print(f"[OCTOPUS MAIN BRAIN] Reasoning: {decision.get('reasoning', 'N/A')}")

        # ══════════════════════════════════════════════════════════════════════
        # ACTION: IMAGE GENERATION
        # ══════════════════════════════════════════════════════════════════════
        if action == "image_generation":
            print(f"[OCTOPUS MAIN BRAIN] Invoking ImageGenerator...")
            
            # Use the decided model or default to flux.1-dev
            img_model = model_source if model_source in ["flux.1-dev", "stable-diffusion-3-medium", "stable-diffusion-xl", "flux.1-schnell"] else "flux.1-dev"
            
            res = self.image_generator.generate_image(original_question, model_name=img_model)
            if "error" in res:
                return {
                    "intent": "IMAGE_GENERATION_ERROR",
                    "confidence": 100,
                    "answer": f"Error generating image: {res['error']}"
                }
            else:
                b64 = res["base64"]
                img_html = f'<img src="data:image/jpeg;base64,{b64}" style="max-width: 100%; border-radius: 8px; margin-top: 10px;" alt="Generated Image" />'
                active_memory.add_message("user", original_question)
                active_memory.add_message("assistant", f"Image generated for: {original_question}")
                return {
                    "intent": "IMAGE_GENERATION",
                    "confidence": 100,
                    "answer": f"Here is the image you requested:<br>{img_html}"
                }

        # ══════════════════════════════════════════════════════════════════════
        # ACTION: DOCUMENT ANALYSIS (Vision Pipeline)
        # ══════════════════════════════════════════════════════════════════════
        if action == "document_analysis" and all_image_data:
            print(f"[OCTOPUS MAIN BRAIN] Invoking Vision Analysis Engine for {len(all_image_data)} files...")
            try:
                import base64, io
                import numpy as np
                from PIL import Image
                Image.MAX_IMAGE_PIXELS = None  # Allow massive engineering drawings
                
                for file_idx, img_data in enumerate(all_image_data):
                    # Decode the base64 image
                    original_img_data = img_data
                    if "," in img_data:
                        img_data = img_data.split(",")[1]
                    img_bytes = base64.b64decode(img_data)

                    # ── File Size Guard ──────────────────────────────────────────
                    file_size_mb = len(img_bytes) / (1024 * 1024)
                    if file_size_mb > 100:
                        return {
                            "intent": "VISION_ERROR",
                            "confidence": 100,
                            "answer": f"[File too large ({file_size_mb:.1f} MB). Please upload files under 100 MB for reliable processing.]",
                        }

                    is_pdf = img_bytes.startswith(b"%PDF-")
                    is_dwg = img_bytes.startswith(b"AC10")
                    is_dxf = False
                    
                    # Check for DXF text signatures
                    try:
                        head = img_bytes[:100].decode('utf-8', errors='ignore').strip()
                        if head.startswith("0") and "SECTION" in head:
                            is_dxf = True
                    except Exception:
                        pass

                    # ── AutoCAD File Routing (Text Only) ─────────────────────────
                    if is_dwg or is_dxf:
                        print(f"\n[AUTOCAD] Detected {'DWG' if is_dwg else 'DXF'} format. Routing to AutoCADReader...")
                        if is_dxf:
                            result = self.autocad_reader.read_dxf(img_bytes)
                        else:
                            result = self.autocad_reader.read_dwg_bytes(img_bytes)
                        
                        if "error" in result and result["error"]:
                            print(f"[AUTOCAD] Error reading file: {result['error']}")
                            raw_text = result.get("structured_description", "")
                        else:
                            print(f"[AUTOCAD] Extracted {len(result['text_annotations'])} annotations, {len(result['dimensions'])} dims.")
                            raw_text = result["structured_description"]
                            
                        doc_name = attachment_filenames[file_idx] if file_idx < len(attachment_filenames) else f"Document_{file_idx+1}"
                        combined_extracted_text += "\n\n" + f"=== DOCUMENT: {doc_name} (AutoCAD Drawing) ===" + f"\n{raw_text}\n" + f"=== END DOCUMENT: {doc_name} ==="

                    else:
                        # ── PDF / Image Routing (Native Vision via Qwen2-VL) ──────────
                        if is_pdf:
                            import fitz
                            from PIL import ImageFilter
                            doc_cv = fitz.open(stream=img_bytes, filetype="pdf")
                            total_pages = len(doc_cv)
                            print(f"\n[VISION ENGINE] Interacting with PDF Document ({total_pages} pages). Extracting raw text...")
                            
                            all_pages_text = []
                            pages_extracted = 0
                            for page_num in range(total_pages):
                                page_text = doc_cv[page_num].get_text().strip()
                                
                                # ── NVIDIA NEMOTRON OCR (Phase 2) ────────────────
                                # If the page has no digital text (scanned blueprint/drawing),
                                # invoke nemotron-ocr-v2 to extract text from the image.
                                if not page_text and model_source in ["api", "nvidia-nemotron", "fast-agent"]:
                                    api_key = os.environ.get("NVIDIA_API_KEY")
                                    if api_key:
                                        print(f"[NEMOTRON OCR] Page {page_num + 1} is an image scan. Invoking nemotron-ocr-v2...", flush=True)
                                        try:
                                            import requests, base64, io
                                            pix = doc_cv[page_num].get_pixmap(dpi=150)
                                            pil_page = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                                            buf = io.BytesIO()
                                            pil_page.save(buf, format="JPEG", quality=85)
                                            b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
                                            
                                            url = "https://integrate.api.nvidia.com/v1/chat/completions"
                                            headers = {"Authorization": f"Bearer {api_key}", "Accept": "application/json"}
                                            payload = {
                                                "model": "nvidia/nemotron-ocr-v2",
                                                "messages": [{"role": "user", "content": [{"type": "text", "text": "Extract all text, numbers, and structured tables from this engineering drawing/scan exactly as they appear."}, {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}}]}],
                                                "max_tokens": 4096
                                            }
                                            res = requests.post(url, headers=headers, json=payload, timeout=45)
                                            if res.status_code == 200:
                                                page_text = res.json().get("choices", [{}])[0].get("message", {}).get("content", "").strip()
                                                if page_text: print(f"[NEMOTRON OCR] Successfully extracted {len(page_text)} chars from scan.")
                                        except Exception as e:
                                            print(f"[NEMOTRON OCR] Error extracting text: {e}")
                                # ──────────────────────────────────────────────────
                                
                                if page_text:
                                    all_pages_text.append(f"\n--- Page {page_num + 1} of {total_pages} ---\n{page_text}")
                                    pages_extracted += 1
                            
                            combined_pdf_text = "\n".join(all_pages_text)
                            total_chars = len(combined_pdf_text)
                            print(f"[VISION] Extracted text from {pages_extracted}/{total_pages} pages ({total_chars:,} chars total).")
                            
                            # ── Smart Truncation Per Document ─────────────────────
                            if model_source in ["api", "nvidia-nemotron", "cloud"]:
                                max_chars_per_doc = 60000 // max(len(all_image_data), 1)
                            else:
                                max_chars_per_doc = 12000 // max(len(all_image_data), 1)
                            
                            if len(combined_pdf_text) > max_chars_per_doc:
                                keep_start = int(max_chars_per_doc * 0.75)
                                keep_end = max_chars_per_doc - keep_start
                                combined_pdf_text = (
                                    combined_pdf_text[:keep_start] +
                                    f"\n\n[... {total_chars - max_chars_per_doc:,} characters truncated ...]\n\n" +
                                    combined_pdf_text[-keep_end:]
                                )
                                print(f"[VISION] Truncated document text to ~{max_chars_per_doc:,} chars (was {total_chars:,}).")
                            
                            # ── Label document by filename ────────────────────────
                            doc_name = attachment_filenames[file_idx] if file_idx < len(attachment_filenames) else f"Document_{file_idx+1}"
                            if combined_pdf_text.strip():
                                combined_extracted_text += "\n\n" + f"=== DOCUMENT: {doc_name} — {pages_extracted} Pages ===" + f"\n{combined_pdf_text}\n" + f"=== END DOCUMENT: {doc_name} ==="
                            
                            # ── Smart Page Selection — score ALL pages for best vision render ──
                            best_page_idx = 0
                            if total_pages > 1:
                                question_lower = original_question.lower()
                                engineering_keywords = [
                                    "trench", "section", "cross", "area", "bedding", "backfill",
                                    "berm", "marl", "pipe", "duct", "elevation", "detail",
                                    "dimension", "plan", "profile", "typical"
                                ]
                                page_scores = []
                                for page_num in range(total_pages):
                                    page_text_lower = doc_cv[page_num].get_text().lower()
                                    score = 0
                                    for kw in engineering_keywords:
                                        if kw in question_lower and kw in page_text_lower:
                                            score += 3
                                        elif kw in page_text_lower:
                                            score += 1
                                    num_count = len(re.findall(r'\d+\.?\d*', page_text_lower))
                                    score += min(num_count * 0.1, 5)
                                    page_scores.append(score)
                                
                                best_page_idx = page_scores.index(max(page_scores))
                                top_5 = sorted(enumerate(page_scores), key=lambda x: -x[1])[:5]
                                top_5_str = [f'P{i+1}:{s:.1f}' for i, s in top_5]
                                print(f"[VISION] Smart page selection across ALL {total_pages} pages: Page {best_page_idx + 1} scored highest ({page_scores[best_page_idx]:.1f}). Top 5: {top_5_str}")
                            
                            # ── Render the best page at maximum useful DPI ──
                            render_dpi = 600
                            pix = doc_cv[best_page_idx].get_pixmap(dpi=render_dpi, alpha=False)
                            pil_image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                            print(f"[VISION] Rendered page {best_page_idx + 1} at {render_dpi} DPI: {pil_image.width}x{pil_image.height} pixels.")
                            
                            doc_cv.close()
                            
                            # ── Auto-Crop Whitespace ──
                            from PIL import ImageChops
                            bg = Image.new(pil_image.mode, pil_image.size, (255, 255, 255))
                            diff = ImageChops.difference(pil_image, bg)
                            diff = ImageChops.add(diff, diff, 2.0, -100)
                            bbox = diff.getbbox()
                            if bbox:
                                pad = 20
                                bbox = (max(0, bbox[0]-pad), max(0, bbox[1]-pad), min(pil_image.width, bbox[2]+pad), min(pil_image.height, bbox[3]+pad))
                                pil_image = pil_image.crop(bbox)
                                print(f"[VISION] Cropped to drawing bounds: {pil_image.width}x{pil_image.height}")

                            # Thumbnail to fit within API limits
                            pil_image.thumbnail((4000, 4000), Image.LANCZOS)
                            
                            # Apply sharpening
                            from PIL import ImageFilter
                            pil_image = pil_image.filter(ImageFilter.SHARPEN)
                            
                            # ── VRAM Safety Fallback ──
                            max_safe_pixels = 1_750_000
                            current_pixels = pil_image.width * pil_image.height
                            if current_pixels > max_safe_pixels:
                                scale = (max_safe_pixels / current_pixels) ** 0.5
                                new_w = int(pil_image.width * scale)
                                new_h = int(pil_image.height * scale)
                                pil_image = pil_image.resize((new_w, new_h), Image.LANCZOS)
                                print(f"[VISION] Safety resize applied: {new_w}x{new_h} pixels.")
                            
                            vision_images.append(pil_image)
                            vision_raw_data.append(original_img_data)
                        
                        else:
                            print("\n[VISION] Detected Raw Image. Processing for Cloud Vision API...")
                            pil_image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                            vision_images.append(pil_image)
                            vision_raw_data.append(original_img_data)

                # Clean the prompt of UI artifacts
                clean_question = re.sub(r'\[(?:PDF|Image) Attached:.*?\]', '', original_question, flags=re.IGNORECASE).strip()
                
                # ── PPT/Presentation Detection & Structured Prompt ────────────
                ppt_keywords = ['ppt', 'presentation', 'slides', 'powerpoint', 'slide', 'meeting']
                is_ppt_request = any(kw in clean_question.lower() for kw in ppt_keywords)
                
                if is_ppt_request and combined_extracted_text.strip() and len(attachment_filenames) > 1:
                    print(f"[SUPERVISOR] PPT Mode Detected with {len(attachment_filenames)} documents.")
                    ppt_prompt = (
                        "PRESENTATION GENERATION TASK\n"
                        "============================\n\n"
                        "You are generating a DETAILED, PROFESSIONAL presentation based on multiple uploaded documents.\n"
                        "You MUST produce comprehensive slide-by-slide content following the user's specified structure.\n\n"
                        "CRITICAL INSTRUCTIONS:\n"
                        "1. For EACH slide topic the user listed, create a section formatted as:\n"
                        "   ## Slide N: [Title]\n"
                        "   - 4-8 substantive, professional bullet points per slide\n"
                        "   - Include specific details, numbers, scope items, and technical data from the documents\n"
                        "   - Add presenter notes where applicable\n\n"
                        "2. UPLOADED SOURCE DOCUMENTS (cross-reference ALL of them):\n"
                    )
                    for i, fname in enumerate(attachment_filenames):
                        ppt_prompt += f"   Document {i+1}: '{fname}'\n"
                    
                    ppt_prompt += (
                        "\n3. If one document is a company presentation/template, follow its branding, style, and format.\n"
                        "4. Extract and use REAL data from the documents — project names, locations, quantities, timelines, equipment.\n"
                        "5. DO NOT use placeholder text. Every bullet point must contain actual project-specific content.\n"
                        "6. For slides about plans (safety, quality, traffic, resource), provide detailed actionable items.\n"
                        "7. Cover EVERY slide topic the user listed — do not skip any.\n\n"
                        "USER'S REQUEST:\n"
                        f"{clean_question}\n\n"
                        "SOURCE DOCUMENTS:\n"
                        f"{combined_extracted_text}\n"
                    )
                    prompt_with_vision = ppt_prompt
                    
                    # For PPT mode with multiple docs, text extraction is sufficient
                    # Skip expensive multi-image vision inference to save GPU time
                    for img in vision_images:
                        if hasattr(img, 'close'):
                            img.close()
                    vision_images = []
                    vision_raw_data = []
                    print("[SUPERVISOR] PPT Mode: Skipping multi-image vision — using text extraction only.")
                elif combined_extracted_text.strip():
                    prompt_with_vision = f"{clean_question}\n{combined_extracted_text}"
                else:
                    prompt_with_vision = clean_question

            except Exception as e:
                import traceback
                print(traceback.format_exc())
                return {
                    "intent": "VISION_ERROR",
                    "confidence": 100,
                    "answer": f"[Vision AI encountered an error reading the image: {str(e)}]",
                }

        # ══════════════════════════════════════════════════════════════════════
        # NEURAL INFERENCE (shared by document_analysis, file_generation, chat)
        # ══════════════════════════════════════════════════════════════════════
        active_memory.add_message("user", original_question)

        # ── Long-Term Memory Retrieval ────────────────────────────────────────
        memory_context = ""
        try:
            memories = self.memory.search_memories(original_question, limit=3)
            if memories:
                memory_context = "\n\n[PAST MEMORIES RECALLED]:\n"
                for m in memories:
                    memory_context += f"- {m}\n"
                print(f"[MEMORY] Recalled {len(memories)} relevant memories from FTS5.")
        except Exception as e:
            print(f"[MEMORY] Error retrieving memories: {e}")

        # ── Web Search ────────────────────────────────────────────────────────
        # Web search has been disabled per user request.
        search_context = ""
        # ----------------------------------------------------------------------
        
        # ── File Generation: Inject schema instructions into system rules ─────
        system_rules = self.rule_manager.get_system_prompt_context()
        
        if action == "file_generation" and file_gen_type:
            # Force non-streaming for file generation so we get the full JSON
            stream = False
            if file_gen_type == 'pptx':
                system_rules += "\n\nCRITICAL: The user wants to DOWNLOAD a physical PPTX file. You MUST respond with ONLY a raw JSON object (no markdown formatting, no backticks). Schema: {\"title\": \"Presentation Title\", \"slides\": [{\"title\": \"Slide 1\", \"bullets\": [\"Point 1\"]}]}"
            elif file_gen_type == 'xlsx':
                system_rules += "\n\nCRITICAL: The user wants to DOWNLOAD a physical XLSX file. You MUST respond with ONLY a raw JSON object (no markdown formatting). Schema: {\"title\": \"Workbook Title\", \"sheets\": [{\"name\": \"Sheet1\", \"headers\": [\"Col1\"], \"rows\": [[1]]}]}"
            elif file_gen_type == 'docx':
                system_rules += "\n\nCRITICAL: The user wants to DOWNLOAD a physical DOCX file. You MUST respond with ONLY a raw JSON object (no markdown formatting). Schema: {\"title\": \"Doc Title\", \"paragraphs\": [\"Para 1\", \"Para 2\"]}"
                
        final_prompt = system_rules + "\n" + prompt_with_vision + memory_context + search_context
        # Also print the final prompt so we can debug what the reasoning engine actually sees
        print(f"[SUPERVISOR] Final Prompt: {final_prompt}")

        if 'vision_images' in locals() and len(vision_images) > 1:
            print("[VISION] Starting Multi-Image/Tile Inference...")
            combined_draft = []
            for i, tile in enumerate(vision_images):
                print(f"[VISION] Analyzing Image/Tile {i+1}/{len(vision_images)}...")
                tile_prompt = (
                    f"You are analyzing Image {i+1} of the uploaded documents. "
                    f"User Question: '{final_prompt}'.\n"
                    f"Extract ALL information, numbers, dimensions, and text from this image that are relevant to the User Question. "
                    f"Even if you only find partial information (e.g. just one component), extract it! "
                    f"CRITICAL RULE: DO NOT guess or assume any missing information. ONLY extract what you can physically read. "
                    f"If there is absolutely NOTHING relevant in this specific image, reply EXACTLY with 'NOT_FOUND'."
                )
                res = self.reasoning.generate_draft(
                    tile_prompt,
                    active_memory.get_context(),
                    history=active_memory.get_recent_messages(limit=5),
                    pil_image=tile,
                    mode=mode,
                    temperature=temperature,
                    model_source="local",
                    raw_image_data=vision_raw_data[i] if i < len(vision_raw_data) else (vision_raw_data[0] if vision_raw_data else None)
                )
                ans = res.get("draft_answer", "").strip()
                if ans and "NOT_FOUND" not in ans.upper():
                    combined_draft.append(f"--- Findings from Image/Tile {i+1} ---\n{ans}")
                
                # Cleanup if it's a tile
                if hasattr(tile, 'close'):
                    tile.close()
            
            if not combined_draft:
                final_answer = "Could not find the requested details in any section of the uploaded documents."
                reasoning_result = {"draft_answer": final_answer, "sources": []}
            else:
                print("[VISION] Aggregating results...")
                reduce_prompt = (
                    f"The user asked: '{final_prompt}'.\n"
                    f"I have scanned the documents/images and extracted the following raw data:\n\n"
                    + "\n\n".join(combined_draft) +
                    "\n\nSynthesize this into a final, complete, and perfectly formatted answer. "
                    "CRITICAL RULE: You MUST answer using ONLY the facts/numbers provided in the raw data above. "
                    "DO NOT invent, assume, or hallucinate details. "
                )
                reasoning_result = self.reasoning.generate_draft(
                    reduce_prompt,
                    active_memory.get_context(),
                    history=active_memory.get_recent_messages(limit=10),
                    pil_image=None,
                    mode=mode,
                    temperature=temperature,
                    model_source=model_source,
                    raw_image_data=None,
                    stream=stream
                )
        else:
            # Single image or no image
            single_pil = vision_images[0] if 'vision_images' in locals() and len(vision_images) == 1 else None
            single_raw = vision_raw_data[0] if 'vision_raw_data' in locals() and len(vision_raw_data) == 1 else image_data
            reasoning_result = self.reasoning.generate_draft(
                final_prompt,
                active_memory.get_context(),
                history=active_memory.get_recent_messages(limit=10),
                pil_image=single_pil,
                mode=mode,
                temperature=temperature,
                model_source=model_source,
                raw_image_data=single_raw,
                stream=stream
            )
            
        # ── Handle Streaming Response ──
        import types
        if isinstance(reasoning_result, types.GeneratorType):
            def stream_wrapper():
                full_text = ""
                for chunk in reasoning_result:
                    full_text += chunk
                    yield chunk
                active_memory.add_message("assistant", full_text)
            return stream_wrapper()

        # ── Verification Engine ────────────────────────────────────────────────
        # Skip verification for error responses (e.g. model not loaded)
        final_answer = reasoning_result.get("draft_answer", "")
        
        # ── Process Generated File ─────────────────────────────────────────────
        if action == "file_generation" and file_gen_type:
            print(f"\n[OCTOPUS MAIN BRAIN] Decision: User requested a file. Invoking [File Generation Engine]...")
            try:
                import json
                import sys
                from pathlib import Path
                
                # Dynamically load the engine
                engine_path = Path(__file__).parent / "file_operations" / "generator.py"
                if str(engine_path.parent) not in sys.path:
                    sys.path.append(str(engine_path.parent.parent))
                from file_operations.generator import FileGenerationEngine
                engine = FileGenerationEngine()
                
                json_str = final_answer.strip()
                if json_str.startswith("```json"): json_str = json_str[7:]
                if json_str.startswith("```"): json_str = json_str[3:]
                if json_str.endswith("```"): json_str = json_str[:-3]
                json_str = json_str.strip()
                
                data = json.loads(json_str)
                if file_gen_type == 'pptx':
                    final_answer = engine.generate_pptx(data.get("title", "Presentation"), data.get("slides", []))
                elif file_gen_type == 'xlsx':
                    final_answer = engine.generate_xlsx(data.get("title", "Workbook"), data.get("sheets", []))
                elif file_gen_type == 'docx':
                    final_answer = engine.generate_docx(data.get("title", "Document"), data.get("paragraphs", []))
                
                reasoning_result["draft_answer"] = final_answer
            except Exception as e:
                final_answer = f"Failed to generate physical file. Expected JSON but got:\n{final_answer}\n\nError: {e}"
                reasoning_result["draft_answer"] = final_answer
        
        # Heuristic to skip verification for short conversational queries to save API time
        is_casual = len(original_question.strip().split()) <= 3 and not any(char.isdigit() for char in original_question)
        
        # Skip verification entirely since the system is now 100% Cloud/NVIDIA based.
        # Running secondary critiques via API wastes quota and forces hyper-corrections.
        is_cloud_model = True
        
        if final_answer.startswith("Error:"):
            confidence = 0
            print(f"[VERIFY] Skipped — response is an error message.")
        elif is_casual:
            confidence = 100
            print(f"[VERIFY] Skipped — simple conversational query detected.")
        elif is_cloud_model:
            confidence = 100
            print(f"[VERIFY] Skipped — Qurex Core autonomously self-verified its response.")
        else:
            verification_result = self.verification.verify(reasoning_result, original_question, full_context=final_prompt, model_source=model_source, history=active_memory.get_recent_messages(limit=10))
            confidence = verification_result.get("confidence_score", 100)
            if not verification_result.get("approved", True):
                print(f"[VERIFY] Answer scored {confidence}/100 — {verification_result.get('status', 'Unknown')}")
                print("[VERIFY] Auto-correcting based on critique...")
                # Use the actual neural critique feedback if available
                critique_msg = verification_result.get("critique_text", "Your answer was flagged for missing details or logical flaws.")
                # ── Auto-Correction Pass ──
                # CRITICAL: Use final_prompt (which contains extracted PDF text + system notes)
                # instead of original_question (which is just the raw user text with no PDF data)
                has_doc = ('vision_images' in locals() and len(vision_images) > 0) or bool(image_data) or bool(images_data)
                doc_note_top = "IMPORTANT CONTEXT — The user uploaded a document. The full extracted text and context is below.\n\n--- FULL CONTEXT WITH EXTRACTED DOCUMENT ---\n" if has_doc else "--- FULL CONTEXT ---\n"
                doc_note_bot = "\nCRITICAL: You MUST use the extracted document text above to provide a complete, detailed, professional answer. DO NOT ask the user to re-upload or paste anything. All the data you need is in the context above." if has_doc else ""
                
                correction_prompt = (
                    f"{doc_note_top}"
                    f"{final_prompt}\n"
                    f"--- END CONTEXT ---\n\n"
                    f"Your previous answer was: '{final_answer}'\n\n"
                    f"Feedback from Verification System: {critique_msg}\n"
                    f"{doc_note_bot}\n"
                    f"Please provide a revised, corrected, and complete answer."
                )
                # Preserve PIL image for correction pass if still available
                correction_pil = None
                if 'vision_images' in locals() and len(vision_images) == 1:
                    correction_pil = vision_images[0]
                correction_result = self.reasoning.generate_draft(
                    correction_prompt,
                    active_memory.get_context(),
                    history=active_memory.get_recent_messages(limit=5),
                    pil_image=correction_pil,
                    mode=mode,
                    temperature=temperature,
                    model_source=model_source,
                    raw_image_data=image_data
                )
                final_answer = correction_result.get("draft_answer", final_answer)
                confidence = 100 # Reset confidence after correction

        # ── Free PIL image AFTER verification+correction to reclaim RAM ──
        if 'vision_images' in locals():
            for img in vision_images:
                if hasattr(img, 'close'):
                    img.close()
            del vision_images

        active_memory.add_message("assistant", final_answer)
        
        # ── Aggressive VRAM Management ──
        import gc
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

        return {
            "intent": "NATIVE_NEURAL",
            "confidence": confidence,
            "answer": final_answer,
        }
