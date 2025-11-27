#!/usr/bin/env python3
"""
Script to ingest documents into ChromaDB vector store.
"""
import sys
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).parent.parent))

from core.vectorstore import VectorStoreManager
from app.config import settings

def main():
    print(f"Ingesting documents from: {settings.DOCUMENTS_DIR}")
    
    manager = VectorStoreManager()
    manager.ingest_documents()
    
    # Verify ingestion
    count = len(manager.vectorstore.get()["ids"])
    print(f"Successfully ingested {count} chunks into ChromaDB")
    print(f"Vector store persisted at: {settings.VECTORDB_PATH}")

if __name__ == "__main__":
    main()