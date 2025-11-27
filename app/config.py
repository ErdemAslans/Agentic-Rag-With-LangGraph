from pydantic_settings import BaseSettings
from pathlib import Path

class Settings(BaseSettings):
    PROJECT_ROOT: Path = Path(__file__).parent.parent
    
    # Ollama
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3.1"
    
    # Embeddings
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    
    # Paths
    DOCUMENTS_DIR: Path = PROJECT_ROOT / "data" / "documents"
    DATABASE_PATH: Path = PROJECT_ROOT / "data" / "retail.db"
    VECTORDB_PATH: Path = PROJECT_ROOT / "vectordb"
    CHECKPOINT_DB: Path = PROJECT_ROOT / "checkpoints.db"
    
    # RAG settings
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 200
    RETRIEVAL_K: int = 4
    MAX_RETRIES: int = 2
    
    class Config:
        env_file = ".env"

settings = Settings()