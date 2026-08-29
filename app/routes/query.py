from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from app.rag.pipeline import RAGPipeline

router = APIRouter()
rag_pipeline = RAGPipeline()


class QueryRequest(BaseModel):
    """Query request model"""
    question: str


@router.post("/query")
async def query_documents(request: QueryRequest):
    """
    Ask a question about uploaded documents.
    
    Args:
        request: QueryRequest containing the question
        
    Returns:
        Answer grounded in the uploaded documents
    """
    try:
        if not request.question.strip():
            raise HTTPException(
                status_code=400,
                detail="Question cannot be empty"
            )
        
        # Generate answer using RAG pipeline
        answer = rag_pipeline.generate_answer(request.question)
        
        return {
            "question": request.question,
            "answer": answer
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing query: {str(e)}"
        )