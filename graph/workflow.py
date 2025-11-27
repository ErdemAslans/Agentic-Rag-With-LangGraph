"""
LangGraph workflow compilation with SqliteSaver - persistent memory!
Just like Ed Donner's checkpointing pattern.
"""
import sqlite3
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver
from graph.state import AgentState
from graph.nodes import (
    router_node,
    rag_node,
    sql_node,
    general_node,
    grader_node,
    rewriter_node,
    generator_node
)
from app.config import settings

# ============ EDGE FUNCTIONS ============

def route_by_type(state: AgentState) -> str:
    """Route based on query classification."""
    query_type = state.get("query_type", "rag")
    routes = {
        "rag": "rag_node",
        "sql": "sql_node",
        "general": "general_node"
    }
    return routes.get(query_type, "rag_node")

def route_after_grading(state: AgentState) -> str:
    """Decide: generate answer or rewrite query."""
    is_relevant = state.get("is_relevant", False)
    retry_count = state.get("retry_count", 0)
    
    if is_relevant:
        return "generator"
    
    if retry_count < settings.MAX_RETRIES:
        return "rewriter"
    
    # Max retries, generate anyway
    return "generator"

# ============ BUILD THE GRAPH ============

def create_workflow():
    """Create and compile the LangGraph workflow."""
    
    # Initialize graph with State
    graph_builder = StateGraph(AgentState)
    
    # Add all nodes
    graph_builder.add_node("router", router_node)
    graph_builder.add_node("rag_node", rag_node)
    graph_builder.add_node("sql_node", sql_node)
    graph_builder.add_node("general_node", general_node)
    graph_builder.add_node("grader", grader_node)
    graph_builder.add_node("rewriter", rewriter_node)
    graph_builder.add_node("generator", generator_node)
    
    # Set entry point
    graph_builder.set_entry_point("router")
    
    # Router -> conditional edges
    graph_builder.add_conditional_edges(
        "router",
        route_by_type,
        {
            "rag_node": "rag_node",
            "sql_node": "sql_node",
            "general_node": "general_node"
        }
    )
    
    # RAG/SQL -> Grader
    graph_builder.add_edge("rag_node", "grader")
    graph_builder.add_edge("sql_node", "grader")
    
    # General -> END (skip grading)
    graph_builder.add_edge("general_node", END)
    
    # Grader -> conditional edges
    graph_builder.add_conditional_edges(
        "grader",
        route_after_grading,
        {
            "generator": "generator",
            "rewriter": "rewriter"
        }
    )
    
    # Rewriter -> back to Router (retry loop!)
    graph_builder.add_edge("rewriter", "router")
    
    # Generator -> END
    graph_builder.add_edge("generator", END)
    
    # ============ COMPILE WITH SQLITE SAVER ============
    # This is the magic - persistent memory across sessions!
    
    conn = sqlite3.connect(str(settings.CHECKPOINT_DB), check_same_thread=False)
    memory = SqliteSaver(conn)
    
    graph = graph_builder.compile(checkpointer=memory)
    
    return graph

# Create singleton
workflow = create_workflow()

def run_query(question: str, thread_id: str = "default") -> dict:
    """Run a query through the workflow."""
    
    config = {"configurable": {"thread_id": thread_id}}
    
    initial_state = {
        "messages": [{"role": "user", "content": question}],
        "query_type": None,
        "context": None,
        "is_relevant": False,
        "relevance_score": 0.0,
        "retry_count": 0,
        "final_answer": None
    }
    
    result = workflow.invoke(initial_state, config=config)
    
    return {
        "question": question,
        "query_type": result.get("query_type"),
        "answer": result.get("final_answer", "No answer generated"),
        "is_relevant": result.get("is_relevant"),
        "relevance_score": result.get("relevance_score"),
        "retries": result.get("retry_count", 0)
    }