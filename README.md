# Hybrid RAG workspace

A bring-your-own-key app for chatting with documents. Every visitor uploads the documents they want to use, enters their own Groq API key, and builds a private index for their Streamlit session. The benchmark research papers in the repository are not loaded by the app.

## What it does

- Accepts PDF, DOCX, Markdown, HTML, and TXT files (up to 10 files, 25 MB each, 100 MB total).
- Chunks uploaded documents and indexes them in a session-specific local Qdrant store.
- Supports dense retrieval, hybrid dense plus BM25 retrieval, and hybrid retrieval with cross-encoder reranking.
- Chats with the selected Groq model and shows source file and page citations.
- Lets each visitor provide their own AI rules and Groq API key.

## Run locally

Use Python 3.12. FastEmbed depends on ONNX Runtime wheels that may not be available for newer Python versions.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The app starts without a key. Enter your own Groq API key in the sidebar before asking questions. The app does not read `GROQ_API_KEY` from `.env` or deployment secrets.

To run the benchmark/evaluation script too, install its additional dependencies:

```powershell
pip install -r requirements-dev.txt
```

The evaluation script can then read `GROQ_API_KEY` from a local `.env` file. Keep that file private; it is ignored by Git.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub. The app entrypoint is `app.py`.
2. In Streamlit Community Cloud, create an app from the repository and select the branch and `app.py` entrypoint.
3. In Advanced settings, select Python 3.12, then deploy.
4. Share the app URL. Visitors provide their own Groq API key in the app; do not add your key to Community Cloud secrets.

Community Cloud installs the root `requirements.txt`. The separate `requirements-dev.txt` is only for running project evaluation locally.

## Key and document handling

- The app has no shared provider key. A visitor's key is held in that active Streamlit session and sent to Groq for that visitor's requests. The app does not write it to a file or database.
- Uploaded files are processed on the app host. After indexing, the original upload files are deleted; retrieved text remains in that session's temporary Qdrant index until the visitor clears the workspace or the host removes its temporary files. It is not a durable store.
- Questions and retrieved document passages are sent to Groq to generate answers. Review Groq's current data-handling terms before uploading sensitive material.
- Session indexes are isolated from other Streamlit sessions. The app does not provide accounts, persistent workspaces, or access control. Anyone with a public app URL can use the app and its host resources.

## Project layout

```text
app.py                 Streamlit upload and chat interface
src/ingestion.py       Document parsing and chunking
src/vector_store.py    Dense and sparse Qdrant indexing
src/retrieval.py       Dense, hybrid, and reranked retrieval
src/generation.py      Groq answer generation and citations
src/eval.py            Ragas benchmark evaluation
```
