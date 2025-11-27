"""
All graph nodes - using structured outputs like Ed Donner's Evaluator pattern!
"""
from typing import Dict, Any
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field
from graph.state import AgentState
from graph.tools import tool_rag, tool_sql
from app.config import settings

# Initialize LLMs
llm = ChatOllama(model=settings.OLLAMA_MODEL, temperature=0)

# ============ STRUCTURED OUTPUTS (like Ed's EvaluatorOutput) ============

class RouterOutput(BaseModel):
    """Structured output for routing decisions."""
    query_type: str = Field(description="One of: rag, sql, general")
    reasoning: str = Field(description="Why this route was chosen")

class GraderOutput(BaseModel):
    """Structured output for grading relevance."""
    is_relevant: bool = Field(description="Whether the context is relevant")
    score: float = Field(description="Relevance score 0.0 to 1.0")
    feedback: str = Field(description="Explanation of the grading")

# LLMs with structured output
router_llm = llm.with_structured_output(RouterOutput)
grader_llm = llm.with_structured_output(GraderOutput)

# ============ ROUTER NODE ============

def router_node(state: AgentState) -> Dict[str, Any]:
    """Route the query to the appropriate retrieval method."""
    
    # Get the last user message
    last_message = state["messages"][-1]
    question = last_message.content if hasattr(last_message, 'content') else str(last_message)
    
    system = """You are a query router. Classify the question:
- "sql": Questions needing specific numbers, sales data, counts, rankings
- "rag": Questions about policies, guidelines, procedures, reports
- "general": Greetings, general questions not about retail data
"""
    
    messages = [
        SystemMessage(content=system),
        HumanMessage(content=f"Classify this question: {question}")
    ]
    
    result = router_llm.invoke(messages)
    
    print(f"[Router] Query type: {result.query_type} - {result.reasoning}")
    
    return {
        "query_type": result.query_type,
        "messages": [AIMessage(content=f"Routing to: {result.query_type}")]
    }

# ============ RAG NODE ============

def rag_node(state: AgentState) -> Dict[str, Any]:
    """Retrieve from vector store."""
    last_user_msg = None
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage) or (hasattr(msg, 'type') and msg.type == 'human'):
            last_user_msg = msg.content if hasattr(msg, 'content') else str(msg)
            break
    
    if not last_user_msg:
        last_user_msg = str(state["messages"][0])
    
    context = tool_rag.invoke(last_user_msg)
    
    print(f"[RAG] Retrieved context: {len(context)} chars")
    
    return {
        "context": context,
        "messages": [AIMessage(content=f"Retrieved documents for: {last_user_msg[:50]}...")]
    }

# ============ SQL NODE ============

def sql_node(state: AgentState) -> Dict[str, Any]:
    """Query the database."""
    last_user_msg = None
    for msg in reversed(state["messages"]):
        if isinstance(msg, HumanMessage) or (hasattr(msg, 'type') and msg.type == 'human'):
            last_user_msg = msg.content if hasattr(msg, 'content') else str(msg)
            break
    
    if not last_user_msg:
        last_user_msg = str(state["messages"][0])
    
    context = tool_sql.invoke(last_user_msg)
    
    print(f"[SQL] Query result: {len(context)} chars")
    
    return {
        "context": context,
        "messages": [AIMessage(content=f"Queried database for: {last_user_msg[:50]}...")]
    }

# ============ GENERAL NODE ============

def general_node(state: AgentState) -> Dict[str, Any]:
    """Handle general queries without retrieval."""
    last_user_msg = state["messages"][-1]
    question = last_user_msg.content if hasattr(last_user_msg, 'content') else str(last_user_msg)
    
    response = llm.invoke(f"Respond helpfully to: {question}")
    
    return {
        "context": "",
        "final_answer": response.content,
        "is_relevant": True,  # Skip grading for general
        "messages": [AIMessage(content=response.content)]
    }

# ============ GRADER NODE (like Ed's Evaluator!) ============

def grader_node(state: AgentState) -> Dict[str, Any]:
    """Grade the relevance of retrieved context."""
    
    # Get original question
    question = None
    for msg in state["messages"]:
        if isinstance(msg, HumanMessage) or (hasattr(msg, 'type') and msg.type == 'human'):
            question = msg.content if hasattr(msg, 'content') else str(msg)
            break
    
    context = state.get("context", "")
    
    if not context:
        return {
            "is_relevant": False,
            "relevance_score": 0.0,
            "messages": [AIMessage(content="No context to grade")]
        }
    
    system = """You are a relevance grader. Assess if the context contains information to answer the question.
Give a score from 0.0 to 1.0 and decide if it's relevant (score >= 0.6)."""
    
    user = f"""Question: {question}

Context: {context[:2000]}

Grade the relevance."""
    
    messages = [SystemMessage(content=system), HumanMessage(content=user)]
    result = grader_llm.invoke(messages)
    
    print(f"[Grader] Relevant: {result.is_relevant}, Score: {result.score}")
    
    return {
        "is_relevant": result.is_relevant,
        "relevance_score": result.score,
        "messages": [AIMessage(content=f"Grader feedback: {result.feedback}")]
    }

# ============ REWRITER NODE ============

def rewriter_node(state: AgentState) -> Dict[str, Any]:
    """Rewrite the question for better retrieval."""
    
    # Get original question
    question = None
    for msg in state["messages"]:
        if isinstance(msg, HumanMessage) or (hasattr(msg, 'type') and msg.type == 'human'):
            question = msg.content if hasattr(msg, 'content') else str(msg)
            break
    
    retry_count = state.get("retry_count", 0)
    
    prompt = f"""The question didn't retrieve relevant information.
Original question: {question}

Rewrite it to be more specific and likely to find relevant documents.
Return only the rewritten question."""
    
    response = llm.invoke(prompt)
    rewritten = response.content.strip()
    
    print(f"[Rewriter] Retry {retry_count + 1}: {rewritten}")
    
    return {
        "retry_count": retry_count + 1,
        "messages": [HumanMessage(content=rewritten)]  # New question goes back to router
    }

# ============ GENERATOR NODE ============

def generator_node(state: AgentState) -> Dict[str, Any]:
    """Generate final answer from context."""
    
    # Get original question
    question = None
    for msg in state["messages"]:
        if isinstance(msg, HumanMessage) or (hasattr(msg, 'type') and msg.type == 'human'):
            question = msg.content if hasattr(msg, 'content') else str(msg)
            break
    
    context = state.get("context", "No context available.")
    
    prompt = f"""Answer the question based on the context.

Context:
{context}

Question: {question}

Provide a clear, concise answer. Cite sources when possible."""
    
    response = llm.invoke(prompt)
    
    print(f"[Generator] Answer generated")
    
    return {
        "final_answer": response.content,
        "messages": [AIMessage(content=response.content)]
    }