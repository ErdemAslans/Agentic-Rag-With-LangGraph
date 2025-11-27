"""
FastAPI application for the Agentic RAG system.
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import uuid

from graph.workflow import run_query, workflow
from core.vectorstore import VectorStoreManager

app = FastAPI(
    title="Agentic RAG API",
    description="LangGraph-powered RAG with routing, grading, and self-correction",
    version="1.0.0"
)

# ============ REQUEST/RESPONSE MODELS ============

class QueryRequest(BaseModel):
    question: str
    thread_id: Optional[str] = None

class QueryResponse(BaseModel):
    question: str
    query_type: Optional[str]
    answer: str
    is_relevant: bool
    relevance_score: float
    retries: int
    thread_id: str

class IngestResponse(BaseModel):
    message: str
    chunks: int

# ============ ENDPOINTS ============

@app.get("/")
async def root():
    return {
        "service": "Agentic RAG API",
        "status": "running",
        "endpoints": ["/query", "/ingest", "/health", "/history"]
    }

@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Process a question through the RAG pipeline."""
    try:
        thread_id = request.thread_id or str(uuid.uuid4())
        
        result = run_query(request.question, thread_id)
        
        return QueryResponse(
            question=result["question"],
            query_type=result["query_type"],
            answer=result["answer"],
            is_relevant=result["is_relevant"],
            relevance_score=result["relevance_score"],
            retries=result["retries"],
            thread_id=thread_id
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/ingest", response_model=IngestResponse)
async def ingest():
    """Ingest documents into the vector store."""
    try:
        manager = VectorStoreManager()
        manager.ingest_documents()
        
        # Get count (approximate)
        count = len(manager.vectorstore.get()["ids"])
        
        return IngestResponse(
            message="Documents ingested successfully",
            chunks=count
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/history/{thread_id}")
async def get_history(thread_id: str):
    """Get conversation history for a thread (using SqliteSaver!)."""
    try:
        config = {"configurable": {"thread_id": thread_id}}
        state = workflow.get_state(config)
        
        if state.values:
            messages = state.values.get("messages", [])
            return {
                "thread_id": thread_id,
                "message_count": len(messages),
                "messages": [
                    {"role": getattr(m, 'type', 'unknown'), "content": getattr(m, 'content', str(m))}
                    for m in messages[-10:]  # Last 10
                ]
            }
        return {"thread_id": thread_id, "messages": []}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health():
    return {"status": "healthy"}