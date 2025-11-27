from typing import List
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from core.embeddings import get_embeddings
from app.config import settings

class VectorStoreManager:
    def __init__(self):
        self.embeddings = get_embeddings()
        self._vectorstore = None
    
    @property
    def vectorstore(self) -> Chroma:
        if self._vectorstore is None:
            self._vectorstore = Chroma(
                collection_name="retail_docs",
                embedding_function=self.embeddings,
                persist_directory=str(settings.VECTORDB_PATH)
            )
        return self._vectorstore
    
    def ingest_documents(self):
        """Load and embed all documents."""
        loader = DirectoryLoader(
            str(settings.DOCUMENTS_DIR),
            glob="**/*.txt",
            loader_cls=TextLoader
        )
        documents = loader.load()
        
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP
        )
        chunks = splitter.split_documents(documents)
        
        self.vectorstore.add_documents(chunks)
        print(f"Ingested {len(chunks)} chunks")
    
    def search(self, query: str, k: int = None) -> List[Document]:
        k = k or settings.RETRIEVAL_K
        return self.vectorstore.similarity_search(query, k=k)