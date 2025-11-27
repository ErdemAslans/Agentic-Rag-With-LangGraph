"""
State definition using TypedDict - just like Ed Donner's course!
"""
from typing import TypedDict, Annotated, List, Optional, Literal
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    """State that flows through the graph."""
    # Messages with reducer (like Ed's pattern)
    messages: Annotated[list, add_messages]
    
    # Routing decision
    query_type: Optional[Literal["rag", "sql", "general"]]
    
    # Retrieved context
    context: Optional[str]
    
    # Grading results
    is_relevant: bool
    relevance_score: float
    
    # Control flow
    retry_count: int
    
    # Final output
    final_answer: Optional[str]