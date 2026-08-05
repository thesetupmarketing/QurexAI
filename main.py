import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import sys
import os
import asyncio

# Silence Windows ProactorEventLoop WinError 10054
if sys.platform == 'win32':
    import asyncio.proactor_events
    _original_call_connection_lost = asyncio.proactor_events._ProactorBasePipeTransport._call_connection_lost

    def _patched_call_connection_lost(self, exc):
        try:
            _original_call_connection_lost(self, exc)
        except ConnectionResetError:
            pass

    asyncio.proactor_events._ProactorBasePipeTransport._call_connection_lost = _patched_call_connection_lost

# Add the project root to the python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from contextlib import asynccontextmanager

supervisor = None

def _init_supervisor():
    """Initialize SupervisorAI."""
    global supervisor
    if supervisor is not None:
        return
    
    from actions.supervisor import SupervisorAI
    
    print("\nInitializing SupervisorAI...")
    supervisor = SupervisorAI()
    
    # ═══ FREE ALL RAM — FORCE EVERYTHING TO GPU ═══
    import gc
    gc.collect()
    
    # Print GPU banner AFTER model is safely loaded
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        
        vram_used = torch.cuda.memory_allocated(0) / 1024**3
        vram_reserved = torch.cuda.memory_reserved(0) / 1024**3
        vram_total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        
        print(f"\n=======================================================")
        print(f"[SYSTEM ONLINE] QurexAI is running 100% on GPU!")
        print(f"Hardware: {torch.cuda.get_device_name(0)}")
        print(f"-------------------------------------------------------")
        print(f"  Dedicated VRAM Used:  {vram_used:.2f} GB (model weights)")
        print(f"  Dedicated VRAM Free:  {vram_total - vram_reserved:.2f} GB (for inference)")
        print(f"  Dedicated VRAM Total: {vram_total:.1f} GB")
        print(f"-------------------------------------------------------")
        
        # Show RAM usage to confirm it's minimal
        try:
            import psutil
            ram = psutil.virtual_memory()
            process = psutil.Process()
            proc_ram = process.memory_info().rss / 1024**3
            print(f"  System RAM Used by AI: {proc_ram:.2f} GB (Python overhead only)")
            print(f"  System RAM Free:       {ram.available / 1024**3:.1f} GB")
        except ImportError:
            pass
        
        print(f"=======================================================\n")
    else:
        print(f"\n=======================================================")
        print(f"[SYSTEM ONLINE] QurexAI is running on CPU.")
        print(f"=======================================================\n")

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize the model at startup
    _init_supervisor()
    yield
    print("\nShutting down SupervisorAI...")

app = FastAPI(title="QurexAI Core API", version="1.0", lifespan=lifespan)

# CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from fastapi.staticfiles import StaticFiles

from fastapi.responses import RedirectResponse

@app.get("/")
def root():
    return RedirectResponse(url="/web/")

# Serve the Web and Mobile UI static files natively
app.mount("/web", StaticFiles(directory="ui/web", html=True), name="web")
app.mount("/mobile", StaticFiles(directory="ui/mobile", html=True), name="mobile")

# Serve the generated files for download
import os
os.makedirs("generated_files", exist_ok=True)
app.mount("/downloads", StaticFiles(directory="generated_files"), name="downloads")

from pydantic import BaseModel
from fastapi import Request
from dotenv import load_dotenv

# Load .env file for API keys (e.g., NVIDIA_API_KEY)
load_dotenv()

class QueryRequest(BaseModel):
    question: str
    image_base64: str = None
    images_base64: list[str] = None
    filenames: list[str] = None
    session_id: str = None
    mode: str = "chat"
    temperature: float = 0.7
    model_source: str = "local"
    stream: bool = False

@app.post("/api/v1/query")
async def query_ai(payload: QueryRequest, request: Request):
    global supervisor
    if supervisor is None:
        return {"answer": "Error: SupervisorAI not initialized yet."}
        
    # Use provided session_id, or default to the user's IP address
    session_id = payload.session_id or request.client.host
        
    # Run blocking inference in a thread pool so the FastAPI event loop stays responsive
    response_data = await asyncio.to_thread(
        supervisor.handle_request,
        payload.question, 
        image_data=payload.image_base64,
        images_data=payload.images_base64,
        session_id=session_id,
        mode=payload.mode,
        temperature=payload.temperature,
        model_source=payload.model_source,
        stream=payload.stream,
        filenames=payload.filenames
    )
    
    import types
    from fastapi.responses import StreamingResponse
    
    # If the response is a generator, return it as a Server-Sent Events stream
    if isinstance(response_data, types.GeneratorType):
        return StreamingResponse(response_data, media_type="text/event-stream")
    
    # Return raw text payload so the UI can parse Markdown correctly
    if isinstance(response_data, dict) and "answer" in response_data:
        return response_data
    else:
        return {"answer": str(response_data)}

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=False)
