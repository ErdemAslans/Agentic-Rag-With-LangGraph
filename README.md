# Agentic RAG System with LangGraph

A production-ready Agentic RAG system built with LangGraph's native features, implementing Ed Donner's patterns for multi-agent orchestration.

## Architecture

```
User Query → Router → [RAG/SQL/General] → Grader → [Generator/Rewriter]
                ↑                                        ↓
                └──────── Self-correction loop ←─────────┘
```

## Key Features

- **Multi-Agent Pattern**: Router, Grader, Rewriter, Generator agents
- **Structured Outputs**: Pydantic models for routing and grading decisions
- **SqliteSaver**: Persistent conversation memory across sessions
- **Self-Correction**: Automatic query rewriting when context isn't relevant
- **Tool Integration**: RAG and SQL as first-class LangChain tools
- **FastAPI**: Production-ready API with proper error handling

## Tech Stack

- **Orchestration**: LangGraph (StateGraph, ToolNode, SqliteSaver)
- **LLM**: Ollama (llama3.1/mistral) - LOCAL
- **Embeddings**: HuggingFace sentence-transformers
- **Vector Store**: ChromaDB
- **Database**: SQLite (also for checkpointing)
- **API**: FastAPI + Uvicorn

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Start Ollama

```bash
ollama pull llama3.1
ollama serve
```

### 3. Setup Database

```bash
cd agentic-rag
python scripts/setup_database.py
```

### 4. Run the API

```bash
uvicorn app.main:app --reload
```

### 5. Test the System

First, ingest documents:
```bash
curl -X POST http://localhost:8000/ingest
```

Then query:
```bash
# RAG query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the inventory guidelines?"}'

# SQL query
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What were total sales in Istanbul?"}'

# Get history
curl http://localhost:8000/history/[thread_id]
```

## LangGraph Patterns (Ed Donner Style)

### 1. State Management with TypedDict

```python
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]  # Reducer pattern
    query_type: Optional[Literal["rag", "sql", "general"]]
    context: Optional[str]
    is_relevant: bool
    relevance_score: float
    retry_count: int
    final_answer: Optional[str]
```

### 2. Structured Outputs

```python
class RouterOutput(BaseModel):
    query_type: str = Field(description="One of: rag, sql, general")
    reasoning: str = Field(description="Why this route was chosen")

# Usage
router_llm = llm.with_structured_output(RouterOutput)
```

### 3. SqliteSaver for Persistent Memory

```python
conn = sqlite3.connect(str(settings.CHECKPOINT_DB), check_same_thread=False)
memory = SqliteSaver(conn)
graph = graph_builder.compile(checkpointer=memory)
```

### 4. Self-Correction Loop

```python
def route_after_grading(state: AgentState) -> str:
    if state.get("is_relevant"):
        return "generator"
    if state.get("retry_count") < MAX_RETRIES:
        return "rewriter"
    return "generator"
```

## Interview Talking Points

1. **State Management**: "I use TypedDict with add_messages reducer for maintaining conversation state"

2. **Structured Outputs**: "Router and Grader use Pydantic models with with_structured_output()"

3. **Memory**: "SqliteSaver provides persistent checkpointing across sessions"

4. **Self-Correction**: "The Grader evaluates context relevance, triggering rewrites if needed"

5. **Tool Pattern**: "RAG and SQL are LangChain Tools, easily extensible with ToolNode"

## Docker

```bash
docker build -t agentic-rag .
docker run -p 8000:8000 agentic-rag
```

## Project Structure

```
agentic-rag/
├── app/               # FastAPI application
├── graph/             # LangGraph components
│   ├── state.py       # TypedDict state
│   ├── nodes.py       # All agent nodes
│   ├── tools.py       # RAG & SQL tools
│   └── workflow.py    # Graph compilation
├── core/              # Core utilities
├── data/              # Sample data
└── scripts/           # Setup scripts
```