# 📄 RAG Document Q&A API

An AI-powered REST API that lets you upload documents (PDF/TXT) and ask natural language questions — answered using **Retrieval-Augmented Generation (RAG)**.

Built with **FastAPI**, **LangChain**, **FAISS**, and **Groq LLM**.

---

## 🚀 Features

- 📤 Upload PDF or TXT documents via REST API
- 🔍 Semantic search using FAISS vector store
- 🤖 AI-generated answers grounded in your documents (no hallucinations)
- ⚡ Fast responses powered by Groq's LLaMA3 model
- 📚 Multi-document support — index multiple files
- 🧩 Clean modular architecture (routes, RAG pipeline, utils)
- 📖 Auto-generated Swagger UI docs at `/docs`

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| FastAPI | REST API framework |
| LangChain | RAG pipeline orchestration |
| FAISS | Vector similarity search |
| HuggingFace Embeddings | `all-MiniLM-L6-v2` for text embeddings |
| Groq API | LLaMA3 LLM for answer generation |
| PyMuPDF | PDF text extraction |
| Uvicorn | ASGI server |

---

## 📂 Project Structure

```
rag-document-qa-api/
├── app/
│   ├── main.py              # FastAPI app & middleware
│   ├── routes/
│   │   ├── upload.py        # POST /upload
│   │   └── query.py         # POST /query
│   ├── rag/
│   │   ├── embedder.py      # Chunk & embed documents → FAISS
│   │   ├── retriever.py     # Semantic search from FAISS
│   │   └── pipeline.py      # Full RAG chain (retrieve → generate)
│   └── utils/
│       └── pdf_parser.py    # PDF & TXT text extraction
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository
```bash
git clone https://github.com/praveen27645/rag-document-qa-api.git
cd rag-document-qa-api
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure environment variables
```bash
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

> Get a **free** Groq API key at [console.groq.com](https://console.groq.com)

### 5. Run the server
```bash
uvicorn app.main:app --reload
```

Visit **http://localhost:8000/docs** for the interactive Swagger UI.

---

## 🔗 API Endpoints

### `GET /health`
Health check.
```json
{ "status": "ok", "message": "RAG Document Q&A API is running!" }
```

### `POST /upload`
Upload a PDF or TXT document.
- **Body:** `multipart/form-data` with `file` field
- **Response:**
```json
{
  "message": "document.pdf uploaded and indexed successfully.",
  "characters_indexed": 4521
}
```

### `POST /query`
Ask a question about uploaded documents.
- **Body:**
```json
{ "question": "What are the key findings of the report?" }
```
- **Response:**
```json
{
  "question": "What are the key findings of the report?",
  "answer": "The key findings include..."
}
```

---

## 🧠 How RAG Works

```
User uploads PDF
      ↓
Text extracted (PyMuPDF)
      ↓
Split into chunks (LangChain TextSplitter)
      ↓
Embedded → stored in FAISS index
      ↓
User asks a question
      ↓
Question embedded → top-k similar chunks retrieved
      ↓
Chunks + question sent to Groq LLM
      ↓
Grounded answer returned via API
```

---

## 📌 Use Cases

- Internal knowledge base Q&A
- Legal/medical document analysis
- Research paper querying
- Customer support FAQ automation

---

## 👨‍💻 Author

**Halo Praveen**
Computer Science (AI/ML) — GITAM Deemed to be University
[GitHub](https://github.com/praveen27645)

---

## 📄 License

MIT License
