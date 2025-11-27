import sqlite3
from app.config import settings

def get_schema() -> str:
    """Get database schema as string."""
    conn = sqlite3.connect(settings.DATABASE_PATH)
    cursor = conn.cursor()
    
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = cursor.fetchall()
    
    schema_parts = []
    for (table_name,) in tables:
        cursor.execute(f"PRAGMA table_info({table_name});")
        columns = cursor.fetchall()
        col_defs = [f"  {col[1]} {col[2]}" for col in columns]
        schema_parts.append(f"TABLE {table_name}:\n" + "\n".join(col_defs))
    
    conn.close()
    return "\n\n".join(schema_parts)

def execute_sql(sql: str) -> dict:
    """Execute SQL and return results."""
    try:
        conn = sqlite3.connect(settings.DATABASE_PATH)
        conn.row_factory = sqlite3.Row
        cursor = conn.cursor()
        cursor.execute(sql)
        rows = cursor.fetchall()
        columns = [d[0] for d in cursor.description] if cursor.description else []
        conn.close()
        
        return {
            "success": True,
            "columns": columns,
            "data": [dict(row) for row in rows],
            "row_count": len(rows)
        }
    except Exception as e:
        return {"success": False, "error": str(e)}