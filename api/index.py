import os
import httpx
from fastapi import FastAPI, Request, HTTPException

app = FastAPI(title="QurexAI Gateway")

BACKEND_URL = os.getenv("QUREX_BACKEND_URL")

@app.get("/")
async def root():
    return {"status": "online", "service": "QurexAI Gateway"}

@app.post("/api/v1/query")
async def query(request: Request):
    if not BACKEND_URL:
        raise HTTPException(
            status_code=503,
            detail="AI backend is not configured"
        )

    payload = await request.json()

    async with httpx.AsyncClient(timeout=120) as client:
        response = await client.post(
            f"{BACKEND_URL.rstrip('/')}/api/v1/query",
            json=payload
        )

    return response.json()