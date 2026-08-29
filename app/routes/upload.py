from fastapi import APIRouter, UploadFile, File, HTTPException
from app.utils.pdf_parser import extract_text
from app.rag.embedder import embed_and_store
import os
import shutil

router = APIRouter()

UPLOAD_DIR = "uploaded_docs"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@router.post("/", summary="Upload a PDF or TXT document")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename.endswith((".pdf", ".txt")):
        raise HTTPException(status_code=400, detail="Only PDF and TXT files are supported.")

    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    text = extract_text(file_path)
    if not text.strip():
        raise HTTPException(status_code=422, detail="Could not extract text from the document.")

    embed_and_store(text, source=file.filename)

    return {
        "message": f"'{file.filename}' uploaded and indexed successfully.",
        "characters_indexed": len(text),
    }
