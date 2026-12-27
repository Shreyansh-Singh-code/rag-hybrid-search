import os
from pathlib import Path
from typing import List, Dict, Any

from unstructured.partition.auto import partition  # |Automatically detects file type and picks right parser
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

def parse_single_file(file_path: Path) -> List[Document]:
    """
    Parses a single file using Unstructured and returns a list of
    LangChain Documents grouped by page number (when available).
    """
    print(f"Parsing: {file_path.name}")
    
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

    docs: List[Document] = []
    for page_num, text_blocks in sorted(pages.items()):
        combined_text = "\n\n".join(text_blocks)
        docs.append(
            Document(
                page_content=combined_text,
                metadata={
                    "source_file": file_path.name,
                    "file_path": str(file_path),
                    "file_type": file_path.suffix.lower(),
                    "page_number": page_num,
                },
            )
        )

    return docs

# Function to scan data/ folder and any subfolder to parse the files

def load_documents(data_dir: str = "data") -> List[Document]:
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
            file_docs = parse_single_file(file_path)
            all_docs.extend(file_docs)
        except Exception as e:
            print(f"  [ERROR] Failed to parse {file_path.name}: {e}")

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
) -> List[Document]:
    """
    End-to-end ingestion: load -> parse -> chunk.
    """
    docs = load_documents(data_dir)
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