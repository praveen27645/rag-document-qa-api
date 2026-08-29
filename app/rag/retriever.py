from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from fastapi import HTTPException
import os

FAISS_INDEX_PATH = "faiss_index"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def retrieve_relevant_chunks(question: str, k: int = 4) -> list:
    """Retrieve top-k relevant document chunks for a given question."""
    if not os.path.exists(FAISS_INDEX_PATH):
        raise HTTPException(
            status_code=404,
            detail="No documents indexed yet. Please upload a document first.",
        )

    vectorstore = FAISS.load_local(
        FAISS_INDEX_PATH, embeddings, allow_dangerous_deserialization=True
    )
    docs = vectorstore.similarity_search(question, k=k)
    return docs
