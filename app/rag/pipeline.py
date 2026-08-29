from app.rag.retriever import retrieve_relevant_chunks
from groq import Groq
import os

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
LLM_MODEL = "llama3-8b-8192"


def run_rag_pipeline(question: str) -> str:
    """Run the full RAG pipeline: retrieve context → generate answer."""
    docs = retrieve_relevant_chunks(question)

    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""You are a helpful AI assistant. Use ONLY the context below to answer the question.
If the answer is not in the context, say "I couldn't find relevant information in the uploaded documents."

Context:
{context}

Question: {question}

Answer:"""

    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2,
        max_tokens=512,
    )

    return response.choices[0].message.content.strip()
