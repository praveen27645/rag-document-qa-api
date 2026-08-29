import fitz  # PyMuPDF
from io import BytesIO


def parse_document(content: bytes, filename: str, file_ext: str) -> str:
    """
    Extract text from PDF or TXT files.
    
    Args:
        content: File content as bytes
        filename: Original filename
        file_ext: File extension (.pdf or .txt)
        
    Returns:
        Extracted text
    """
    if file_ext.lower() == ".pdf":
        return _extract_pdf_text(content)
    elif file_ext.lower() == ".txt":
        return _extract_txt_text(content)
    else:
        raise ValueError(f"Unsupported file type: {file_ext}")


def _extract_pdf_text(content: bytes) -> str:
    """Extract text from PDF using PyMuPDF"""
    try:
        pdf_file = fitz.open(stream=content, filetype="pdf")
        text = ""
        
        for page_num in range(len(pdf_file)):
            page = pdf_file[page_num]
            text += page.get_text()
        
        pdf_file.close()
        return text
    except Exception as e:
        raise ValueError(f"Error extracting text from PDF: {str(e)}")


def _extract_txt_text(content: bytes) -> str:
    """Extract text from TXT file"""
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        # Try with different encoding
        try:
            return content.decode("latin-1")
        except Exception as e:
            raise ValueError(f"Error reading TXT file: {str(e)}")