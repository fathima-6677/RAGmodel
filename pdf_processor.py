"""
PDF processing: extract text and split into overlapping chunks.
"""

from pypdf import PdfReader


def extract_text_from_pdf(uploaded_file) -> tuple[list[dict], int]:
    """
    Extract text from a PDF file object.

    Returns:
        pages: list of {"page": int, "text": str}
        page_count: total number of pages
    """
    reader = PdfReader(uploaded_file)
    page_count = len(reader.pages)
    pages = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        text = text.strip()
        if text:
            pages.append({"page": i + 1, "text": text})

    return pages, page_count


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 600,
    overlap: int = 100,
) -> list[dict]:
    """
    Split page texts into overlapping character-level chunks.

    Each chunk dict contains:
        - "text": chunk text
        - "page": source page number
        - "chunk_id": sequential index
    """
    chunks = []
    chunk_id = 0

    for page_info in pages:
        text = page_info["text"]
        page_num = page_info["page"]
        start = 0

        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(
                    {
                        "text": chunk_text,
                        "page": page_num,
                        "chunk_id": chunk_id,
                    }
                )
                chunk_id += 1
            start += chunk_size - overlap  # slide with overlap

    return chunks
