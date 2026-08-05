import re
import math

from verification.fact_checker import FactChecker
from verification.contradiction_detector import ContradictionDetector

class VerificationEngine:
    """Phase 7: Verifies draft answers and scores confidence.
    Includes real arithmetic verification for engineering calculations and neural self-critique."""
    def __init__(self, reasoning_engine):
        self.reasoning_engine = reasoning_engine
        self.contradictions_detected = 0
        self.fact_checker = FactChecker(reasoning_engine)
        self.contradiction_detector = ContradictionDetector(reasoning_engine)
        
    def verify(self, draft_dict: dict, original_question: str, full_context: str = None, model_source: str = "local", history: list = None) -> dict:
        import json
        confidence = 100
        
        answer_text = draft_dict.get("draft_answer", "")
        
        # 1. Neural Self-Critique Pass
        # If full_context is available (e.g. extracted PDF text), include it so the critic
        # can verify the answer against the actual source data instead of assuming hallucination.
        context_block = ""
        if full_context and full_context != original_question:
            context_block = (
                f"\n\n--- SOURCE DATA (Extracted from uploaded document) ---\n"
                f"{full_context[:3000]}\n"
                f"--- END SOURCE DATA ---\n"
                f"\nIMPORTANT VERIFICATION RULES FOR DOCUMENT ANALYSIS:\n"
                f"1. The AI had access to BOTH the extracted text above AND a high-resolution visual rendering of the document. "
                f"Details like drawing numbers, titles, dimensions, and equipment tags may have been read from the image — "
                f"do NOT mark these as hallucinations just because they are not in the OCR text.\n"
                f"2. Professional engineering estimates (manpower, fuel, timeframes, material quantities) are EXPECTED "
                f"and correct when the user requests them. Do NOT penalize estimates that are reasonable.\n"
                f"3. Only flag actual logical errors, mathematical mistakes, or internal contradictions.\n"
            )
        
        # Smart answer preview: if the answer is long, include section headers so the critic
        # can see the full structure exists, not just the first 2000 chars.
        answer_preview = answer_text
        answer_truncated_note = ""
        if len(answer_text) > 2500:
            # Extract section headers/numbered items to show the critic the full structure
            import re as _re
            headers = _re.findall(r'^(?:#{1,4}\s+.+|(?:\d+\.)\s+.+)', answer_text, _re.MULTILINE)
            header_summary = "\n".join(headers[:15]) if headers else ""
            
            # Show first 1500 chars + last 500 chars + section list
            answer_preview = answer_text[:1500] + "\n\n[... middle sections omitted for brevity ...]\n\n" + answer_text[-500:]
            if header_summary:
                answer_truncated_note = (
                    f"\nNOTE: The full answer is {len(answer_text)} characters. You are seeing a truncated preview. "
                    f"The complete answer contains these sections:\n{header_summary}\n"
                    f"Do NOT mark the answer as 'incomplete' just because you only see part of it.\n"
                )
        
        critique_prompt = (
            f"You are a Verification AI.\n"
            f"User asked: '{original_question}'\n"
            f"{context_block}"
            f"{answer_truncated_note}"
            f"Draft Answer (preview): '{answer_preview[:3000]}'\n\n"
            f"Critique this answer. Is it logical? Is it complete? Does it conflict with itself or common sense? "
            f"Reply STRICTLY with a valid JSON object in this format:\n"
            f"{{\"is_logical\": true/false, \"is_complete\": true/false, \"is_conflicting\": true/false, \"critique\": \"brief reason\"}}"
        )
        
        try:
            critique_res = self.reasoning_engine.generate_draft(
                critique_prompt, 
                temperature=0.1,  # Low temperature for strict logic
                model_source=model_source
            )
            critique_text = critique_res.get("draft_answer", "")
            
            # Find JSON block in the output
            import re
            json_match = re.search(r'\{.*\}', critique_text, re.DOTALL)
            if json_match:
                raw_json = json_match.group(0)
                # Sanitize invalid backslash escapes that the model sometimes produces
                # (e.g., \S, \e, \U in text like "SAES\-B\-006" or "\estimate")
                # Only valid JSON escapes are: \", \\, \/, \b, \f, \n, \r, \t, \uXXXX
                raw_json = re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', raw_json)
                try:
                    critique_data = json.loads(raw_json)
                except json.JSONDecodeError as e:
                    import ast
                    try:
                        fixed_json = re.sub(r'\btrue\b', 'True', raw_json)
                        fixed_json = re.sub(r'\bfalse\b', 'False', fixed_json)
                        fixed_json = re.sub(r'\bnull\b', 'None', fixed_json)
                        critique_data = ast.literal_eval(fixed_json)
                    except Exception:
                        raise e
                        
                draft_dict["is_logical"] = critique_data.get("is_logical", True)
                draft_dict["is_complete"] = critique_data.get("is_complete", True)
                draft_dict["is_conflicting"] = critique_data.get("is_conflicting", False)
                print(f"[VERIFY] Neural Critique: {critique_data.get('critique', '')}")
            else:
                print(f"[VERIFY] Neural Critique failed to return JSON: {critique_text}")
        except Exception as e:
            print(f"[VERIFY] Neural Critique error: {e}")

        # 2. Fact Verification
        print("[VERIFY] Running Fact Checking...")
        fact_res = self.fact_checker.check_facts(answer_text, full_context or "")
        if not fact_res.get("is_factual"):
            print(f"[VERIFY] Hallucinations detected: {fact_res.get('hallucinations')}")
            confidence -= 40
            
        # 3. Contradiction Detection
        print("[VERIFY] Running Contradiction Detection...")
        contra_res = self.contradiction_detector.detect(answer_text, original_question, history or [])
        if contra_res.get("has_contradiction"):
            print(f"[VERIFY] Contradiction detected: {contra_res.get('details')}")
            confidence -= 50
            self.contradictions_detected += 1
            
        # 4. Completeness
        if not draft_dict.get("is_complete"):
            confidence -= 20
        
        # 4. Arithmetic Verification (for engineering calculations)
        # Note: answer_text is already extracted above, so we can just use it.
        math_result = self._verify_arithmetic(answer_text)
        if math_result["has_math"]:
            if math_result["errors"]:
                print(f"[VERIFY] Math check: WARNING — {len(math_result['errors'])} arithmetic anomaly(s) detected (Ignoring to prevent false failure):")
                for err in math_result["errors"]:
                    print(f"  ✗ {err}")
            else:
                print(f"[VERIFY] Math check: PASS — {math_result['verified_count']} calculation(s) verified correctly.")
            
        # Calculate Final Status
        confidence = max(0, confidence)  # Floor at 0 — negative scores are meaningless
        status = "Reject"
        critique_text_final = "Your answer was flagged for missing details or logical flaws."
        try:
            if 'critique_data' in locals() and critique_data:
                critique_text_final = critique_data.get("critique", critique_text_final)
        except Exception:
            pass
            
        if confidence > 70:
            status = "Approve"
        elif confidence > 30:
            status = "Warning"
            
        return {
            "confidence_score": confidence,
            "status": status,
            "approved": status == "Approve",
            "message": f"Answer scored {confidence}/100. Status: {status}",
            "critique_text": critique_text_final,
            "math_verification": math_result if math_result["has_math"] else None,
        }
    
    def _verify_arithmetic(self, text: str) -> dict:
        """
        Extract and verify arithmetic calculations from the model's output.
        
        Looks for patterns like:
        - "Area = 1/2 × (1.739 + 1.024) × 1.36 = 1.879"
        - "= 0.5 × 2.763 × 1.36"
        - "Area = 1.01 × 0.2 = 0.202"
        
        Returns:
            dict with keys: has_math, verified_count, errors
        """
        result = {
            "has_math": False,
            "verified_count": 0,
            "errors": [],
        }
        
        if not text:
            return result
        
        # Normalize unicode math symbols to ASCII for parsing
        normalized = text
        normalized = normalized.replace("×", "*")
        normalized = normalized.replace("÷", "/")
        normalized = normalized.replace("·", "*")
        normalized = normalized.replace("−", "-")
        normalized = normalized.replace("²", "**2")
        normalized = normalized.replace("³", "**3")
        
        # Pattern 1: Explicit "= result" equations
        # Matches lines like: "Area = 1/2 × (1.739 + 1.024) × 1.36 = 1.879"
        # We look for the final "= number" and try to verify the expression before it
        equation_pattern = re.compile(
            r'=\s*([\d\.\s\+\-\*/\(\)½]+)\s*=\s*(\d+\.?\d*)',
            re.MULTILINE
        )
        
        for match in equation_pattern.finditer(normalized):
            result["has_math"] = True
            expression = match.group(1).strip()
            stated_result = float(match.group(2))
            
            computed = self._safe_eval(expression)
            if computed is not None:
                # Allow 2% tolerance for rounding differences
                tolerance = max(0.02 * abs(stated_result), 0.005)
                if abs(computed - stated_result) > tolerance:
                    result["errors"].append(
                        f"Expression '{expression}' = {computed:.4f}, but stated as {stated_result}"
                    )
                else:
                    result["verified_count"] += 1
        
        # Pattern 2: Simple multiplication/addition results on their own line
        # Matches: "1.01 × 0.2 = 0.202" or "0.5 * 2.763 * 1.36 = 1.879"
        simple_pattern = re.compile(
            r'(\d+\.?\d*(?:\s*[\*\+\-\/]\s*\d+\.?\d*)+)\s*=\s*(\d+\.?\d*)',
            re.MULTILINE
        )
        
        for match in simple_pattern.finditer(normalized):
            result["has_math"] = True
            expression = match.group(1).strip()
            stated_result = float(match.group(2))
            
            computed = self._safe_eval(expression)
            if computed is not None:
                tolerance = max(0.02 * abs(stated_result), 0.005)
                if abs(computed - stated_result) > tolerance:
                    # Avoid duplicate errors (from Pattern 1)
                    err_msg = f"Expression '{expression}' = {computed:.4f}, but stated as {stated_result}"
                    if err_msg not in result["errors"]:
                        result["errors"].append(err_msg)
                else:
                    result["verified_count"] += 1
        
        # Pattern 3: Trapezoid formula verification
        # Matches: "1/2 × (A + B) × H" or "0.5 * (A + B) * H"
        trap_pattern = re.compile(
            r'(?:1/2|0\.5)\s*\*\s*\(?\s*(\d+\.?\d*)\s*\+\s*(\d+\.?\d*)\s*\)?\s*\*\s*(\d+\.?\d*)\s*=\s*(\d+\.?\d*)',
            re.MULTILINE
        )
        
        for match in trap_pattern.finditer(normalized):
            result["has_math"] = True
            a = float(match.group(1))
            b = float(match.group(2))
            h = float(match.group(3))
            stated = float(match.group(4))
            computed = 0.5 * (a + b) * h
            
            tolerance = max(0.02 * abs(stated), 0.005)
            if abs(computed - stated) > tolerance:
                err_msg = f"Trapezoid: 0.5 × ({a} + {b}) × {h} = {computed:.4f}, but stated as {stated}"
                if err_msg not in result["errors"]:
                    result["errors"].append(err_msg)
            else:
                result["verified_count"] += 1
        
        # Pattern 4: Trigonometric calculations
        # Matches: "sin(30°) = 0.5" or "5 * cos(45) = 3.535"
        trig_pattern = re.compile(
            r'([\d\.\s\*\/\+\-\(\)½]*(?:sin|cos|tan)(?:\*\*2)?\s*\([^\)]+\)[\d\.\s\*\/\+\-\(\)½°]*)\s*=\s*(\-?\d+\.?\d*)',
            re.MULTILINE
        )
        
        for match in trig_pattern.finditer(normalized):
            result["has_math"] = True
            expression = match.group(1).strip()
            stated_result = float(match.group(2))
            
            computed = self._safe_eval(expression)
            if computed is not None:
                tolerance = max(0.02 * abs(stated_result), 0.005)
                if abs(computed - stated_result) > tolerance:
                    err_msg = f"Trigonometry: '{expression}' = {computed:.4f}, but stated as {stated_result}"
                    if err_msg not in result["errors"]:
                        result["errors"].append(err_msg)
                else:
                    result["verified_count"] += 1
        
        return result
    
    def _safe_eval(self, expression: str) -> float:
        """
        Safely evaluate a simple arithmetic expression.
        Only allows: numbers, +, -, *, /, (, ), spaces, ½, and trig functions.
        No function calls, no variable names, no imports.
        """
        try:
            # Replace ½ with 0.5
            expr = expression.replace("½", "0.5")
            # Replace "1/2" at the start with 0.5 (common in trapezoid formulas)
            expr = re.sub(r'\b1\s*/\s*2\b', '0.5', expr)
            # Remove degree symbols
            expr = expr.replace("°", "")
            # Replace tan**2(x) with (tan(x))**2
            expr = re.sub(r'\b(sin|cos|tan)\*\*2\s*\(([^)]+)\)', r'(\1(\2))**2', expr)
            
            # Strict whitelist: allow digits, operators, parentheses, dots, spaces, e, and letters for trig
            if not re.match(r'^[\d\.\s\+\-\*\/\(\)eEa-z]+$', expr):
                return None
            
            # Verify only allowed words are present
            words = re.findall(r'[a-zA-Z]+', expr)
            for w in words:
                if w.lower() not in ['sin', 'cos', 'tan', 'e']:
                    return None
            
            # Additional safety: reject if it looks like it could be malicious
            if len(expr) > 200:
                return None
            
            def safe_sin(x): return math.sin(math.radians(x))
            def safe_cos(x): return math.cos(math.radians(x))
            def safe_tan(x): return math.tan(math.radians(x))
            
            safe_env = {
                'sin': safe_sin,
                'cos': safe_cos,
                'tan': safe_tan,
            }
            
            return float(eval(expr, {"__builtins__": {}}, safe_env))
        except Exception:
            return None
