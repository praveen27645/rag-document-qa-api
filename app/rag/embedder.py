from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from app.utils.pdf_parser import parse_document
import os
import shutil
from pathlib import Path


class EmbedderService:
    """Service to embed and index documents using FAISS"""
    
    def __init__(self):
        self.embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100,
            separators=["\n\n", "\n", " ", ""]
        )
        self.vector_store_path = "faiss_index"
        self.vector_store = self._load_or_create_vector_store()
    
    def _load_or_create_vector_store(self):
        """Load existing FAISS index or create a new one"""
        if os.path.exists(self.vector_store_path):
            try:
                return FAISS.load_local(
                    self.vector_store_path,
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
            except Exception as e:
                print(f"Could not load existing index: {e}. Creating new one.")
                # Create empty index
                from langchain_core.documents import Document
                return FAISS.from_documents(
                    [Document(page_content="")],
                    self.embeddings
                )
        else:
            # Create empty index
            from langchain_core.documents import Document
            return FAISS.from_documents(
                [Document(page_content="")],
                self.embeddings
            )
    
    async def embed_document(self, content: bytes, filename: str, file_ext: str) -> int:
        """
        Embed and index a document.
        
        Args:
            content: File content as bytes
            filename: Original filename
            file_ext: File extension (.pdf or .txt)
            
        Returns:
            Number of characters indexed
        """
        # Parse document
        text = parse_document(content, filename, file_ext)
        
        if not text.strip():
            raise ValueError("Document contains no extractable text")
        
        # Split into chunks
        chunks = self.text_splitter.split_text(text)
        
        # Add to vector store
        from langchain_core.documents import Document
        docs = [Document(page_content=chunk, metadata={"source": filename}) for chunk in chunks]
        self.vector_store.add_documents(docs)
        
        # Save updated index
        self.vector_store.save_local(self.vector_store_path)
        
        return len(text)
    
    def get_vector_store(self):
        """Get the current vector store"""
        return self.vector_store