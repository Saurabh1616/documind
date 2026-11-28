"""
Document Parser Module for DocuMind.
Handles PDF, DOCX, TXT, and Markdown parsing with page tracking,
table detection, and document statistics.
"""

import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

try:
    import fitz  # PyMuPDF
    HAS_FITZ = True
except ImportError:
    HAS_FITZ = False

try:
    import pypdf
    HAS_PYPDF = True
except ImportError:
    HAS_PYPDF = False

try:
    import docx
    HAS_DOCX = True
except ImportError:
    HAS_DOCX = False


@dataclass
class PageData:
    page_number: int
    text: str
    word_count: int
    tables: List[List[List[str]]] = field(default_factory=list)


@dataclass
class ParsedDocument:
    filename: str
    file_type: str
    total_pages: int
    total_words: int
    full_text: str
    pages: List[PageData]
    toc: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    reading_time_minutes: float = 0.0

    def get_page_text(self, page_num: int) -> str:
        """Retrieve text for a 1-indexed page number."""
        for p in self.pages:
            if p.page_number == page_num:
                return p.text
        return ""


def clean_text(text: str) -> str:
    """Normalize whitespace and remove non-printable characters."""
    if not text:
        return ""
    # Replace non-breaking spaces and excessive newlines
    text = text.replace("\u00a0", " ").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_pdf(file_input: Union[str, Path, io.BytesIO, bytes], filename: str = "document.pdf") -> ParsedDocument:
    """Parse PDF file with PyMuPDF (preferred) or pypdf fallback."""
    pages: List[PageData] = []
    metadata: Dict[str, Any] = {}
    toc: List[Dict[str, Any]] = []

    # Read binary bytes
    if isinstance(file_input, (str, Path)):
        file_bytes = Path(file_input).read_bytes()
    elif isinstance(file_input, io.BytesIO):
        file_bytes = file_input.getvalue()
    elif isinstance(file_input, bytes):
        file_bytes = file_input
    else:
        file_bytes = file_input.read()

    if HAS_FITZ:
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        metadata = {
            "title": doc.metadata.get("title", "") or filename,
            "author": doc.metadata.get("author", "") or "Unknown",
            "subject": doc.metadata.get("subject", "") or "",
            "keywords": doc.metadata.get("keywords", "") or "",
            "creator": doc.metadata.get("creator", "") or "",
            "producer": doc.metadata.get("producer", "") or "",
            "format": "PDF",
        }

        # Table of contents
        try:
            raw_toc = doc.get_toc()
            for item in raw_toc:
                if len(item) >= 3:
                    toc.append({"level": item[0], "title": item[1], "page": item[2]})
        except Exception:
            pass

        for page_idx in range(len(doc)):
            page = doc[page_idx]
            text = page.get_text("text") or ""
            cleaned = clean_text(text)
            words = len(cleaned.split())

            # Detect tables if supported in this PyMuPDF version
            extracted_tables = []
            try:
                if hasattr(page, "find_tables"):
                    tabs = page.find_tables()
                    for t in tabs:
                        extracted_tables.append(t.extract())
            except Exception:
                pass

            pages.append(PageData(
                page_number=page_idx + 1,
                text=cleaned,
                word_count=words,
                tables=extracted_tables
            ))
        doc.close()

    elif HAS_PYPDF:
        reader = pypdf.PdfReader(io.BytesIO(file_bytes))
        metadata = {
            "title": getattr(reader.metadata, "title", None) or filename,
            "author": getattr(reader.metadata, "author", None) or "Unknown",
            "format": "PDF",
        }
        for idx, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            cleaned = clean_text(text)
            pages.append(PageData(
                page_number=idx + 1,
                text=cleaned,
                word_count=len(cleaned.split()),
                tables=[]
            ))
    else:
        raise RuntimeError("No PDF parsing library available (neither PyMuPDF nor pypdf).")

    full_text = "\n\n".join([f"--- Page {p.page_number} ---\n{p.text}" for p in pages if p.text])
    total_words = sum(p.word_count for p in pages)
    reading_time = round(total_words / 200.0, 1)  # average 200 wpm

    return ParsedDocument(
        filename=filename,
        file_type="pdf",
        total_pages=len(pages),
        total_words=total_words,
        full_text=full_text,
        pages=pages,
        toc=toc,
        metadata=metadata,
        reading_time_minutes=reading_time
    )


def parse_docx(file_input: Union[str, Path, io.BytesIO, bytes], filename: str = "document.docx") -> ParsedDocument:
    """Parse DOCX document."""
    if not HAS_DOCX:
        raise RuntimeError("python-docx is not installed.")

    if isinstance(file_input, (str, Path)):
        doc = docx.Document(file_input)
    elif isinstance(file_input, io.BytesIO):
        doc = docx.Document(file_input)
    else:
        doc = docx.Document(io.BytesIO(file_input))

    paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
    text = "\n\n".join(paragraphs)
    cleaned = clean_text(text)
    words = len(cleaned.split())

    # Extract tables
    tables_data = []
    for table in doc.tables:
        t_data = []
        for row in table.rows:
            t_data.append([cell.text.strip() for cell in row.cells])
        if t_data:
            tables_data.append(t_data)

    page = PageData(page_number=1, text=cleaned, word_count=words, tables=tables_data)
    return ParsedDocument(
        filename=filename,
        file_type="docx",
        total_pages=1,
        total_words=words,
        full_text=cleaned,
        pages=[page],
        metadata={"title": filename, "format": "DOCX"},
        reading_time_minutes=round(words / 200.0, 1)
    )


def parse_text(file_input: Union[str, Path, io.BytesIO, bytes], filename: str = "document.txt") -> ParsedDocument:
    """Parse TXT or Markdown file."""
    if isinstance(file_input, (str, Path)):
        content = Path(file_input).read_text(encoding="utf-8", errors="ignore")
    elif isinstance(file_input, io.BytesIO):
        content = file_input.getvalue().decode("utf-8", errors="ignore")
    elif isinstance(file_input, bytes):
        content = file_input.decode("utf-8", errors="ignore")
    else:
        content = file_input.read().decode("utf-8", errors="ignore")

    cleaned = clean_text(content)
    # Estimate virtual pages (roughly 400 words per page)
    words_list = cleaned.split()
    total_words = len(words_list)
    words_per_page = 400
    pages: List[PageData] = []

    if total_words <= words_per_page:
        pages.append(PageData(page_number=1, text=cleaned, word_count=total_words))
    else:
        chunks = [words_list[i:i + words_per_page] for i in range(0, total_words, words_per_page)]
        for idx, chunk in enumerate(chunks):
            page_text = " ".join(chunk)
            pages.append(PageData(page_number=idx + 1, text=page_text, word_count=len(chunk)))

    return ParsedDocument(
        filename=filename,
        file_type="txt",
        total_pages=len(pages),
        total_words=total_words,
        full_text=cleaned,
        pages=pages,
        metadata={"title": filename, "format": "Text"},
        reading_time_minutes=round(total_words / 200.0, 1)
    )


def parse_document(file_input: Union[str, Path, io.BytesIO, bytes], filename: str) -> ParsedDocument:
    """Universal document parser dispatcher based on file extension."""
    lower_name = filename.lower()
    if lower_name.endswith(".pdf"):
        return parse_pdf(file_input, filename=filename)
    elif lower_name.endswith((".docx", ".doc")):
        return parse_docx(file_input, filename=filename)
    elif lower_name.endswith((".txt", ".md", ".csv", ".json", ".py", ".log")):
        return parse_text(file_input, filename=filename)
    else:
        # Default fallback to text parser
        return parse_text(file_input, filename=filename)
