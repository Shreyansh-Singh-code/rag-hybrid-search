from __future__ import annotations

import re
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any

import streamlit as st

from src.generation import DEFAULT_LLM_MODEL, SYSTEM_PROMPT, GroundedGenerator
from src.ingestion import SUPPORTED_EXTENSIONS, run_ingestion
from src.retrieval import HybridRetriever
from src.vector_store import COLLECTION_NAME, HybridVectorStore


APP_TITLE = "Hybrid RAG workspace"
WORKSPACE_ROOT = Path(tempfile.gettempdir()) / "hybrid-rag-workspaces"
RETRIEVAL_MODES = ("Dense only", "Hybrid", "Hybrid + reranker")
MAX_UPLOADS = 10
MAX_FILE_SIZE_MB = 25
MAX_TOTAL_UPLOAD_SIZE_MB = 100

st.set_page_config(page_title=APP_TITLE, page_icon=":material/search:", layout="wide")


def initialize_session() -> None:
    # Remove the old app's env-prefilled key once when an existing session upgrades.
    if "byok_input_initialized" not in st.session_state:
        st.session_state.pop("groq_api_key", None)
        st.session_state.byok_input_initialized = True
    st.session_state.setdefault("workspace_id", uuid.uuid4().hex)
    st.session_state.setdefault("index_path", None)
    st.session_state.setdefault("index_files", [])
    st.session_state.setdefault("chunk_count", 0)
    st.session_state.setdefault("ingestion_warnings", [])
    st.session_state.setdefault("retriever", None)
    st.session_state.setdefault("retriever_mode", None)
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("system_prompt", SYSTEM_PROMPT)
    st.session_state.setdefault("model_name", DEFAULT_LLM_MODEL)
    st.session_state.setdefault("retrieval_mode", "Hybrid + reranker")
    st.session_state.setdefault("top_k", 4)


def safe_upload_name(name: str) -> str:
    """Return a plain filename without path components or unsafe characters."""
    basename = Path(name.replace("\\", "/")).name
    basename = re.sub(r"[^\w.() -]", "_", basename, flags=re.UNICODE).strip(" .")
    return basename or "document"


def build_session_index(
    uploads: list[tuple[str, bytes]],
) -> tuple[Path, int, list[str], list[str]]:
    """Create a new Qdrant index isolated to this browser session."""
    session_root = WORKSPACE_ROOT / st.session_state.workspace_id
    build_root = session_root / uuid.uuid4().hex
    upload_dir = build_root / "uploads"
    db_path = build_root / "qdrant"
    upload_dir.mkdir(parents=True, exist_ok=False)

    stored_to_original: dict[str, str] = {}
    try:
        for position, (original_name, contents) in enumerate(uploads, start=1):
            safe_name = safe_upload_name(original_name)
            stored_name = f"{position:04d}_{safe_name}"
            (upload_dir / stored_name).write_bytes(contents)
            stored_to_original[stored_name] = safe_name

        parse_errors: list[str] = []
        chunks = run_ingestion(str(upload_dir), parser="native", errors=parse_errors)
        if not chunks:
            detail = "\n".join(parse_errors) or "No extractable text was found."
            raise ValueError(detail)

        # Keep the user's original filenames in citations and avoid exposing temp paths.
        for chunk in chunks:
            stored_name = Path(chunk.metadata.get("source_file", "unknown")).name
            chunk.metadata["source_file"] = stored_to_original.get(stored_name, stored_name)
            chunk.metadata.pop("file_path", None)

        store = HybridVectorStore(
            storage_path=str(db_path),
            collection_name=COLLECTION_NAME,
        )
        try:
            store.index_chunks(chunks)
        finally:
            store.client.close()

        # The indexed text stays in the local Qdrant payload; discard original uploads.
        shutil.rmtree(upload_dir, ignore_errors=True)
        return build_root, len(chunks), [name for name, _ in uploads], parse_errors
    except Exception:
        shutil.rmtree(build_root, ignore_errors=True)
        raise


def close_retriever() -> None:
    retriever = st.session_state.get("retriever")
    if retriever is not None:
        retriever.close()
        st.session_state.retriever = None
    st.session_state.retriever_mode = None


def clear_workspace() -> None:
    close_retriever()
    index_path = st.session_state.get("index_path")
    if index_path:
        path = Path(index_path)
        if path.parent.name == st.session_state.workspace_id:
            shutil.rmtree(path, ignore_errors=True)
    st.session_state.index_path = None
    st.session_state.index_files = []
    st.session_state.chunk_count = 0
    st.session_state.ingestion_warnings = []
    st.session_state.messages = []


def get_retriever() -> HybridRetriever:
    retriever = st.session_state.get("retriever")
    if retriever is not None and st.session_state.retriever_mode != st.session_state.retrieval_mode:
        close_retriever()
        retriever = None
    if retriever is None:
        retriever = HybridRetriever(
            storage_path=str(Path(st.session_state.index_path) / "qdrant"),
            collection_name=COLLECTION_NAME,
            use_reranker=st.session_state.retrieval_mode == "Hybrid + reranker",
        )
        st.session_state.retriever = retriever
        st.session_state.retriever_mode = st.session_state.retrieval_mode
    return retriever


def render_sources(sources: list[dict[str, Any]]) -> None:
    if not sources:
        return
    with st.expander(f"Sources ({len(sources)})"):
        for source in sources:
            citation = source.get("citation", "Source")
            filename = source.get("source_file", "unknown")
            page = source.get("page_number", 1)
            st.markdown(f"**[{citation}] {filename} — page {page}**")
            scores = [f"Retrieval score: {source.get('rrf_score', 0.0):.4f}"]
            if source.get("rerank_score") is not None:
                scores.append(f"rerank: {source['rerank_score']:.4f}")
            st.caption(" · ".join(scores))
            st.write(source.get("text", ""))


initialize_session()

st.title(APP_TITLE)
st.caption("Upload documents, choose how retrieval works, and chat with cited answers.")

with st.sidebar:
    st.header("Knowledge base")
    supported_types = sorted(ext.removeprefix(".") for ext in SUPPORTED_EXTENSIONS)
    st.caption(f"Supported formats: {', '.join(supported_types).upper()}")
    uploaded_files = st.file_uploader(
        "Choose documents",
        type=supported_types,
        accept_multiple_files=True,
        max_upload_size=MAX_FILE_SIZE_MB,
        help="Files are kept in a temporary workspace for this browser session.",
    )

    uploaded_snapshot: list[tuple[str, bytes]] = []
    if uploaded_files:
        total_size = sum(file.size for file in uploaded_files)
        if len(uploaded_files) > MAX_UPLOADS:
            st.error(f"Upload up to {MAX_UPLOADS} files at a time.")
        elif total_size > MAX_TOTAL_UPLOAD_SIZE_MB * 1024 * 1024:
            st.error(f"The combined upload limit is {MAX_TOTAL_UPLOAD_SIZE_MB} MB.")
        else:
            uploaded_snapshot = [(file.name, file.getvalue()) for file in uploaded_files]
            st.caption(f"{len(uploaded_snapshot)} document(s) selected")

    st.subheader("Retrieval")
    st.selectbox("Search method", RETRIEVAL_MODES, key="retrieval_mode")
    st.slider("Sources to retrieve", min_value=1, max_value=10, key="top_k")

    st.subheader("AI settings")
    st.text_input(
        "Your Groq API key",
        key="groq_api_key",
        type="password",
        help="Required for your requests. The app does not provide or save a shared API key.",
    )
    st.text_input("Groq model", key="model_name")
    st.text_area(
        "AI rules",
        key="system_prompt",
        height=220,
        help="Retrieved document context is appended automatically. Treat document text as untrusted input.",
    )
    with st.expander("How your key and documents are used"):
        st.write(
            "Bring your own Groq API key. It stays in this active app session and is "
            "sent to Groq with your requests; it is not saved in the app's files or database. "
            "Uploaded documents are indexed in a temporary, session-specific Qdrant store. "
            "Retrieved text and your questions are sent to Groq to generate answers. "
            "Clear your workspace when you finish."
        )
        st.caption(
            "If you publish this app publicly, only upload documents you are allowed to "
            "process on the app host and with Groq."
        )

    has_uploads = bool(uploaded_snapshot)
    build_clicked = st.button(
        "Build knowledge base",
        type="primary",
        width="stretch",
        disabled=not has_uploads,
        icon=":material/database_search:",
    )
    if build_clicked:
        try:
            with st.status("Building your knowledge base", expanded=True) as status:
                status.write("Parsing and chunking uploaded documents…")
                new_index_path, chunks_count, filenames, parse_errors = build_session_index(
                    uploaded_snapshot
                )

                old_index = st.session_state.get("index_path")
                close_retriever()
                st.session_state.index_path = str(new_index_path)
                st.session_state.chunk_count = chunks_count
                st.session_state.index_files = filenames
                st.session_state.ingestion_warnings = parse_errors
                st.session_state.messages = []
                if old_index:
                    old_path = Path(old_index)
                    if old_path.parent.name == st.session_state.workspace_id:
                        shutil.rmtree(old_path, ignore_errors=True)
                status.update(label="Knowledge base ready", state="complete", expanded=False)
            st.rerun()
        except Exception as exc:
            detail = str(exc) if isinstance(exc, ValueError) else type(exc).__name__
            st.error(f"Could not build the knowledge base: {detail}")

    if st.session_state.index_path:
        st.success(
            f"Ready · {len(st.session_state.index_files)} files · "
            f"{st.session_state.chunk_count} chunks"
        )
        for warning in st.session_state.ingestion_warnings:
            st.warning(warning)
        with st.expander("Indexed documents"):
            for filename in st.session_state.index_files:
                st.write(filename)
        if st.button("Clear knowledge base and chat", width="stretch", icon=":material/delete:"):
            clear_workspace()
            st.rerun()
    else:
        st.info("Upload documents and build a knowledge base to begin.")


if not st.session_state.index_path:
    st.container(border=True).markdown(
        "### Start with your documents\n\n"
        "Add PDF, DOCX, Markdown, HTML, or text files in the sidebar. "
        "Your session gets its own local index, so its uploads stay separate from other sessions."
    )
else:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                render_sources(message["sources"])

    api_key = st.session_state.get("groq_api_key", "")
    if not api_key:
        st.warning("Enter your own Groq API key in the sidebar to ask questions.")

    question = st.chat_input(
        "Ask a question about your documents",
        disabled=not bool(api_key),
    )
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            try:
                with st.status("Searching your documents", type="compact") as status:
                    retriever = get_retriever()
                    mode = st.session_state.retrieval_mode
                    if mode == "Dense only":
                        chunks = retriever.search_dense(question, top_k=st.session_state.top_k)
                    else:
                        chunks = retriever.search_hybrid(
                            question,
                            top_k=st.session_state.top_k,
                            rerank=mode == "Hybrid + reranker",
                        )
                    status.update(label="Generating a grounded answer", state="running")
                    history = st.session_state.messages[:-1]
                    generator = GroundedGenerator(
                        model_name=st.session_state.model_name,
                        api_key=api_key,
                        system_prompt=st.session_state.system_prompt,
                    )
                    result = generator.generate(question, chunks, chat_history=history)
                    status.update(label="Answer ready", state="complete")
                answer = result["answer"]
                st.markdown(answer)
                render_sources(result["sources"])
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "sources": result["sources"]}
                )
            except Exception as exc:
                st.error(
                    "The request failed. Check your API key, model name, and Groq quota. "
                    f"Error type: {type(exc).__name__}."
                )
