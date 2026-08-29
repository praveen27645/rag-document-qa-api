from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from app.rag.pipeline import run_rag_pipeline

router = APIRouter()


class QueryRequest(BaseModel):
    question: str

    class Config:
        json_schema_extra = {
            "example": {"question": "What is the main topic of the document?"}
        }


@router.post("/", summary="Ask a question about uploaded documents")
async def query_document(request: QueryRequest):
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    answer = run_rag_pipeline(request.question)
    return {
        "question": request.question,
        "answer": answer,
    }
