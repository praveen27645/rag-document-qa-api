from fastapi import APIRouter, UploadFile, File, HTTPException
from app.rag.embedder import EmbedderService
import os

router = APIRouter()
embedder_service = EmbedderService()


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a PDF or TXT document and index it.
    
    Args:
        file: PDF or TXT file to upload
        
    Returns:
        Success message with character count indexed
    """
    try:
        # Validate file extension
        allowed_extensions = [".pdf", ".txt"]
        file_ext = os.path.splitext(file.filename)[1].lower()
        
        if file_ext not in allowed_extensions:
            raise HTTPException(
                status_code=400,
                detail=f"Only PDF and TXT files are supported. Got: {file_ext}"
            )
        
        # Read file content
        content = await file.read()
        
        # Process and index document
        char_count = await embedder_service.embed_document(content, file.filename, file_ext)
        
        return {
            "message": f"{file.filename} uploaded and indexed successfully.",
            "characters_indexed": char_count
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing document: {str(e)}"
        )