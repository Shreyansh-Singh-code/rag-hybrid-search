# Hybrid RAG Search

A hybrid Retrieval-Augmented Generation project with two connected parts: a public, bring-your-own-key chat app for users' own documents, and a benchmark pipeline for measuring dense, hybrid, and reranked retrieval over a fixed research-paper corpus.

## Try the app

[Open the Hybrid RAG chat app](https://shreyansh-singh-code-rag-hybrid-search-app-ce5gp6.streamlit.app/)

The app is not preloaded with the benchmark papers. Each visitor uploads their own files, provides their own Groq API key, and builds a session-specific knowledge base.

### App features

- Upload text-based PDF, DOCX, Markdown, HTML, and TXT files. Limits: 10 files, 25 MB per file, and 100 MB total. Scanned/image-only PDFs need OCR and are reported when no text can be extracted.
- Set custom AI instructions and choose a Groq model.
- Compare dense-only, dense plus BM25 hybrid search, and hybrid search with cross-encoder reranking.
- Chat with retrieved context, conversation history, and source file/page citations.
- Clear the session's knowledge base and chat when finished.

## Architecture

```text
User uploads (PDF / DOCX / MD / HTML / TXT)
        |
        v
Native upload parsers and 800-character recursive chunks (120 overlap)
        |
        v
Session-specific local Qdrant index
  +-- Dense vectors: BAAI/bge-small-en-v1.5 (384 dimensions)
  +-- Sparse vectors: Qdrant/bm25 with IDF weighting
        |
        v
Dense-only search OR hybrid prefetch (20 dense + 20 BM25) with RRF fusion
        |
        v
Optional Cross-Encoder reranking: BAAI/bge-reranker-base
        |
        v
Groq chat model with retrieved context and source citations
```

The interactive app uses native parsers for uploaded documents. The benchmark ingestion path retains Unstructured parsing, page metadata, and header/footer filtering. Both use the same chunking, vector-store, retrieval, and generation modules.

## Ragas benchmark

The ablation was evaluated on a five-question golden dataset against nine AI research papers (1,498 indexed chunks). Ragas used local `BAAI/bge-small-en-v1.5` embeddings and `openai/gpt-oss-20b` via Groq as the judge model. Scores below are the reported averages:

| Retrieval method | Faithfulness | Answer relevancy | Context precision | Context recall |
| --- | ---: | ---: | ---: | ---: |
| Dense only | 0.400 | 0.548 | 0.400 | 0.200 |
| Hybrid: dense + BM25 RRF | 0.540 | 0.731 | 0.451 | 0.500 |
| Hybrid + cross-encoder reranker | **0.551** | **0.746** | **0.562** | **0.800** |

The reranked method improved all four reported metrics over dense-only retrieval. Two of its 20 metric jobs encountered transient token-per-minute or token-length errors; interpret the reranked averages with that limitation in mind.

## Run the app locally

Use Python 3.12. FastEmbed depends on ONNX Runtime wheels that may not be available for newer Python versions.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The app starts without a shared key. Enter your own Groq API key in the sidebar to chat. The app does not read the key from `.env` or deployment secrets.

## Deploy

The app is hosted on [Streamlit Community Cloud](https://shreyansh-singh-code-rag-hybrid-search-app-ce5gp6.streamlit.app/). To deploy your own copy, push the repository to GitHub, create a Community Cloud app with `app.py` as the entrypoint, and select Python 3.12 in Advanced settings. The root `requirements.txt` contains app runtime dependencies; do not put a shared Groq key in Community Cloud secrets.

## Key and document handling

- Each visitor supplies their own Groq API key. It is held in the active Streamlit session and sent to Groq for that visitor's requests; it is not written to an app file or database.
- Questions and retrieved document passages are sent to Groq to generate answers.
- Uploaded originals are deleted after indexing. Their extracted text remains in the session's temporary Qdrant index until the visitor clears the workspace or the host removes temporary files.
- The app has no accounts, persistent workspaces, or access control. Anyone with a public app URL can use the app and its host resources. Upload only documents you are allowed to process on the app host and with Groq.
- The benchmark's local `data/` documents and `qdrant_storage/` are ignored by Git and are not included in the public app.

## Run the benchmark

Install the additional evaluation dependencies:

```powershell
pip install -r requirements-dev.txt
```

Put the benchmark papers in `data/` and configure a local `.env` file for the evaluation key:

```text
GROQ_API_KEY=your_groq_api_key
```

Then index the papers and run the Ragas evaluation:

```powershell
python -m src.vector_store
python -m src.eval
```

Keep `.env` private. It is ignored by Git. The benchmark corpus itself is not included in this repository.

## Project structure

```text
app.py                 Streamlit upload and chat interface
src/ingestion.py       Document parsing and chunking
src/vector_store.py    Dense and sparse Qdrant indexing
src/retrieval.py       Dense, hybrid, and reranked retrieval
src/generation.py      Groq answer generation and citations
src/eval.py            Ragas benchmark evaluation
requirements.txt       App runtime dependencies
requirements-dev.txt   Additional benchmark dependencies
```
