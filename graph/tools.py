"""
Tools for the LangGraph agent - just like in Ed Donner's course!
These become ToolNode tools that the agent can call.
"""
from langchain_core.tools import Tool
from core.vectorstore import VectorStoreManager
from core.database import get_schema, execute_sql
from langchain_ollama import ChatOllama
from app.config import settings

# Initialize components
vectorstore_manager = VectorStoreManager()
llm = ChatOllama(model=settings.OLLAMA_MODEL, temperature=0)

# ============ RAG TOOL ============
def search_documents(query: str) -> str:
    """Search retail documents for relevant information."""
    docs = vectorstore_manager.search(query)
    if not docs:
        return "No relevant documents found."
    
    results = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get("source", "unknown")
        results.append(f"[Source {i}: {source}]\n{doc.page_content}")
    
    return "\n\n---\n\n".join(results)

tool_rag = Tool(
    name="search_documents",
    func=search_documents,
    description="Search retail documents for policies, guidelines, reports, and general information. Use for questions about procedures, best practices, or summaries."
)

# ============ SQL TOOL ============
def query_database(question: str) -> str:
    """Convert question to SQL and execute against retail database."""
    schema = get_schema()
    
    prompt = f"""You are a SQL expert. Given this schema:

{schema}

Write a SQLite query to answer: {question}

Rules:
- Only SELECT statements
- Limit to 10 rows unless asked otherwise
- Return ONLY the SQL query, nothing else
"""
    
    response = llm.invoke(prompt)
    sql = response.content.strip().replace("```sql", "").replace("```", "").strip()
    
    result = execute_sql(sql)
    
    if result["success"]:
        output = f"SQL: {sql}\n\nResults ({result['row_count']} rows):\n"
        for row in result["data"][:10]:
            output += str(row) + "\n"
        return output
    else:
        return f"SQL Error: {result.get('error')}"

tool_sql = Tool(
    name="query_database",
    func=query_database,
    description="Query the retail database for specific numbers, sales data, inventory counts, store performance, rankings. Use for questions that need exact data."
)

# Export all tools
all_tools = [tool_rag, tool_sql]