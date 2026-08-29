from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from typing import List
import os


class RetrieverService:
    """Service to retrieve relevant documents from FAISS vector store"""
    
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.vector_store_path = "faiss_index"
        self.vector_store = self._load_vector_store()
    
    def _load_vector_store(self):
        """Load FAISS index"""
        if os.path.exists(self.vector_store_path):
            try:
                return FAISS.load_local(
                    self.vector_store_path,
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
            except Exception as e:
                print(f"Error loading vector store: {e}")
                return None
        return None
    
    def retrieve_relevant_chunks(self, query: str, k: int = 5) -> List[Document]:
        """
        Retrieve top-k relevant chunks for a query.
        
        Args:
            query: User question
            k: Number of chunks to retrieve
            
        Returns:
            List of relevant Document chunks
        """
        if self.vector_store is None:
            raise ValueError("No documents indexed. Please upload documents first.")
        
        # Similarity search
        results = self.vector_store.similarity_search(query, k=k)
        return results
    
    def get_retriever(self):
        """Get LangChain retriever object"""
        if self.vector_store is None:
            raise ValueError("No documents indexed. Please upload documents first.")
        
        return self.vector_store.as_retriever(search_kwargs={"k": 5})