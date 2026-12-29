from pathlib import Path
from typing import List, Dict, Any
from html.parser import HTMLParser

from langchain_core.documents import Document # |Langchains standard container
from langchain_text_splitters import RecursiveCharacterTextSplitter # |Smart chunking of sentences

#File extensions to be processed
SUPPORTED_EXTENSIONS = {
    ".txt",
    ".pdf",
    ".docx",
    ".html",
    ".md",
}

#Helper function to parse single file

class _VisibleHTMLText(HTMLParser):
    """Extract visible HTML text while dropping script and style contents."""

    BLOCK_TAGS = {"address", "article", "br", "div", "h1", "h2", "h3", "li", "p", "section", "tr"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._hidden_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "noscript"}:
            self._hidden_depth += 1
        elif tag in self.BLOCK_TAGS and not self._hidden_depth:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript"} and self._hidden_depth:
            self._hidden_depth -= 1
        elif tag in self.BLOCK_TAGS and not self._hidden_depth:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._hidden_depth and data.strip():
            self.parts.append(data.strip())


def _documents_from_pages(file_path: Path, pages: Dict[int, str]) -> List[Document]:
    return [
        Document(
            page_content=text,
            metadata={
                "source_file": file_path.name,
                "file_path": str(file_path),
                "file_type": file_path.suffix.lower(),
                "page_number": page_number,
            },
        )
        for page_number, text in sorted(pages.items())
        if text.strip()
    ]


def _parse_native_file(file_path: Path) -> List[Document]:
    """Parse common upload formats without external temp-file based partitioning."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(file_path))
        if reader.is_encrypted:
            raise ValueError("encrypted PDFs are not supported")
        pages = {
            page_number: page.extract_text() or ""
            for page_number, page in enumerate(reader.pages, start=1)
        }
        return _documents_from_pages(file_path, pages)

    if suffix == ".docx":
        from docx import Document as DocxDocument

        docx_file = DocxDocument(str(file_path))
        text_parts = [paragraph.text.strip() for paragraph in docx_file.paragraphs]
        for table in docx_file.tables:
            for row in table.rows:
                text_parts.append(" | ".join(cell.text.strip() for cell in row.cells))
        text = "\n\n".join(part for part in text_parts if part)
        return _documents_from_pages(file_path, {1: text})

    if suffix in {".txt", ".md"}:
        text = file_path.read_text(encoding="utf-8-sig", errors="replace")
        return _documents_from_pages(file_path, {1: text})

    if suffix == ".html":
        parser = _VisibleHTMLText()
        parser.feed(file_path.read_text(encoding="utf-8-sig", errors="replace"))
        return _documents_from_pages(file_path, {1: "\n".join(parser.parts)})

    raise ValueError(f"unsupported file type: {suffix or '(no extension)'}")


def parse_single_file(file_path: Path, parser: str = "unstructured") -> List[Document]:
    """
    Parses a single file using Unstructured and returns a list of
    LangChain Documents grouped by page number (when available).
    """
    print(f"Parsing: {file_path.name}")

    if parser == "native":
        return _parse_native_file(file_path)
    if parser != "unstructured":
        raise ValueError(f"unknown parser mode: {parser}")

    from unstructured.partition.auto import partition
    
    # strategy="fast" is quick for text-based PDFs. 
    # Switch to "hi_res" later if you have scanned PDFs or complex tables.
    elements = partition(filename=str(file_path), strategy="fast")

    # Group text by page number so every chunk keeps an accurate page citation
    pages: Dict[int, List[str]] = {}
    for el in elements:
        # Unstructured returns elements like Title, NarrativeText, Table, ListItem, Header, Footer.
        # Skipping headers/footers reduces noise in our vector store.
        if el.category in {"Header", "Footer"}:
            continue

        page_num = getattr(el.metadata, "page_number", 1) or 1
        text = el.text.strip()
        if not text:
            continue

        pages.setdefault(page_num, []).append(text)

    return _documents_from_pages(
        file_path,
        {page_num: "\n\n".join(text_blocks) for page_num, text_blocks in pages.items()},
    )

# Function to scan data/ folder and any subfolder to parse the files

def load_documents(
    data_dir: str = "data",
    parser: str = "unstructured",
    errors: List[str] | None = None,
) -> List[Document]:
    """
    Recursively scans `data_dir` and parses all supported files.
    """
    base_path = Path(data_dir)
    if not base_path.exists():
        raise FileNotFoundError(f"Data directory not found: {base_path.resolve()}")

    all_docs: List[Document] = []
    files = [
        p for p in base_path.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    print(f"Found {len(files)} supported file(s) in '{data_dir}'.")
    for file_path in files:
        try:
            file_docs = parse_single_file(file_path, parser=parser)
            all_docs.extend(file_docs)
            if not file_docs and errors is not None:
                errors.append(
                    f"{file_path.name}: no extractable text was found; scanned PDFs may need OCR."
                )
        except Exception as e:
            print(f"  [ERROR] Failed to parse {file_path.name}: {e}")
            if errors is not None:
                reason = str(e) if isinstance(e, ValueError) else type(e).__name__
                errors.append(f"{file_path.name}: {reason}")

    print(f"Total parsed page-level documents: {len(all_docs)}")
    return all_docs


def chunk_documents(
    docs: List[Document],
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> List[Document]:
    """
    Splits Documents into overlapping chunks while preserving all metadata.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(docs)

    # Add a chunk index to metadata for easy debugging and unique referencing
    for idx, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = idx

    print(f"Split {len(docs)} documents into {len(chunks)} chunks.")
    return chunks


def run_ingestion(
    data_dir: str = "data",
    chunk_size: int = 800,
    chunk_overlap: int = 120,
    parser: str = "unstructured",
    errors: List[str] | None = None,
) -> List[Document]:
    """
    End-to-end ingestion: load -> parse -> chunk.
    """
    docs = load_documents(data_dir, parser=parser, errors=errors)
    if not docs:
        print("No documents loaded. Add files to your data directory and retry.")
        return []
    return chunk_documents(docs, chunk_size=chunk_size, chunk_overlap=chunk_overlap)


if __name__ == "__main__":
    result_chunks = run_ingestion("data")
    if result_chunks:
        print("\n--- Sample Chunk ---")
        sample = result_chunks[0]
        print(f"Metadata: {sample.metadata}")
        print(f"Content preview:\n{sample.page_content[:400]}...")
