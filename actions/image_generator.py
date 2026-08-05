import os
import requests
import base64

class ImageGenerator:
    """Handles image generation using NVIDIA's flux.1-dev model."""

    def __init__(self):
        self.invoke_url = "https://ai.api.nvidia.com/v1/genai/black-forest-labs/flux.1-dev"

    def generate_image(self, prompt: str, model_name: str = "flux.1-dev") -> dict:
        api_key = os.environ.get("NVIDIA_API_KEY")
        if not api_key:
            return {"error": "NVIDIA_API_KEY not found in .env file."}

        if model_name == "stable-diffusion-3-medium":
            invoke_url = "https://ai.api.nvidia.com/v1/genai/stabilityai/stable-diffusion-3-medium"
        elif model_name == "stable-diffusion-xl":
            invoke_url = "https://ai.api.nvidia.com/v1/genai/stabilityai/stable-diffusion-xl"
        elif model_name == "flux.1-schnell":
            invoke_url = "https://ai.api.nvidia.com/v1/genai/black-forest-labs/flux.1-schnell"
        else:
            invoke_url = "https://ai.api.nvidia.com/v1/genai/black-forest-labs/flux.1-schnell"

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Accept": "application/json",
        }

        payload = {
            "text_prompts": [{"text": prompt}],
            "seed": 0,
            "steps": 50 if "flux.1-dev" in invoke_url else (4 if "flux.1-schnell" in invoke_url else 30)
        }
        
        # Stability models often require a different set of keys, but the NVIDIA wrapper typically standardizes it.
        if "stable-diffusion-3" in invoke_url or "stable-diffusion-xl" in invoke_url:
            payload["cfg_scale"] = 7.0
            payload["aspect_ratio"] = "1:1"
        # Flux doesn't need mode or explicit width/height in some endpoints, it handles it automatically.

        try:
            print(f"[IMAGE_GEN] Generating image for prompt: '{prompt}' using {model_name}...")
            response = requests.post(invoke_url, headers=headers, json=payload, timeout=120)
            response.raise_for_status()
            response_body = response.json()
            
            b64_img = None
            if "artifacts" in response_body and len(response_body["artifacts"]) > 0:
                b64_img = response_body["artifacts"][0].get("base64")
            elif "data" in response_body and len(response_body["data"]) > 0:
                b64_img = response_body["data"][0].get("b64_json")
            elif "image" in response_body:
                b64_img = response_body["image"]
            elif "b64_json" in response_body:
                b64_img = response_body["b64_json"]
                
            if b64_img:
                return {"success": True, "base64": b64_img}
            else:
                return {"error": f"Image data not found in response: {response_body}"}

        except Exception as e:
            print(f"[IMAGE_GEN] Initial generation failed: {e}. Attempting fallback to flux.1-schnell...", flush=True)
            if "flux.1-schnell" not in invoke_url:
                fallback_url = "https://ai.api.nvidia.com/v1/genai/black-forest-labs/flux.1-schnell"
                payload["steps"] = 4  # Schnell is optimized for few steps
                payload.pop("cfg_scale", None)
                try:
                    fallback_res = requests.post(fallback_url, headers=headers, json=payload, timeout=60)
                    fallback_res.raise_for_status()
                    fallback_body = fallback_res.json()
                    
                    b64_img = None
                    if "artifacts" in fallback_body and len(fallback_body["artifacts"]) > 0:
                        b64_img = fallback_body["artifacts"][0].get("base64")
                    elif "data" in fallback_body and len(fallback_body["data"]) > 0:
                        b64_img = fallback_body["data"][0].get("b64_json")
                    
                    if b64_img:
                        return {"success": True, "base64": b64_img, "note": "Used fallback model flux.1-schnell"}
                except Exception as fallback_e:
                    return {"error": f"Failed to generate image on fallback: {fallback_e}"}
            
            return {"error": f"Failed to generate image: {e}"}
