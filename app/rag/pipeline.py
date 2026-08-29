from langchain.chains import RetrievalQA
from langchain_groq import ChatGroq
from app.rag.retriever import RetrieverService
import os
from dotenv import load_dotenv

load_dotenv()


class RAGPipeline:
    """Complete RAG pipeline: retrieve + generate"""
    
    def __init__(self):
        self.retriever_service = RetrieverService()
        self.llm = ChatGroq(
            model="llama3-70b-8192",
            temperature=0,
            groq_api_key=os.getenv("GROQ_API_KEY")
        )
        self.qa_chain = None
        self._initialize_chain()
    
    def _initialize_chain(self):
        """Initialize the QA chain"""
        try:
            retriever = self.retriever_service.get_retriever()
            self.qa_chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",
                retriever=retriever,
                return_source_documents=True
            )
        except Exception as e:
            print(f"Warning: Could not initialize QA chain: {e}")
    
    def generate_answer(self, question: str) -> str:
        """
        Generate an answer for a question using RAG.
        
        Args:
            question: User question
            
        Returns:
            Grounded answer from documents
        """
        if self.qa_chain is None:
            raise ValueError(
                "No documents indexed yet. Please upload documents first using /upload endpoint."
            )
        
        try:
            result = self.qa_chain({"query": question})
            return result.get("result", "Could not generate answer")
        except Exception as e:
            raise ValueError(f"Error generating answer: {str(e)}")