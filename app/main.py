"""
FastAPI entrypoint for the AI IT Support backend.

Run locally:
    uvicorn app.main:app --reload

Run in production (on EC2):
    uvicorn app.main:app --host 0.0.0.0 --port 8000
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.agent import run_it_support

app = FastAPI(title="AI IT Support API")

# In production, replace "*" with your actual frontend domain
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class Query(BaseModel):
    text: str


@app.get("/health")
def health_check():
    """Used by monitoring/load balancer to confirm the service is alive."""
    return {"status": "ok"}


@app.post("/it-support")
def it_support(query: Query):
    return run_it_support(query.text)