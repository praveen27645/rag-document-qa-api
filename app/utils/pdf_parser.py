import fitz  # PyMuPDF


def extract_text(file_path: str) -> str:
    """Extract text from PDF or TXT files."""
    if file_path.endswith(".pdf"):
        return _extract_from_pdf(file_path)
    elif file_path.endswith(".txt"):
        return _extract_from_txt(file_path)
    return ""


def _extract_from_pdf(file_path: str) -> str:
    text = ""
    with fitz.open(file_path) as doc:
        for page in doc:
            text += page.get_text()
    return text


def _extract_from_txt(file_path: str) -> str:
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()
