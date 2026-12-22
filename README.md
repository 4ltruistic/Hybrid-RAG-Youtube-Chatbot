# Hybrid Retrieval RAG YouTube Chatbot

A production-structured **Hybrid Retrieval RAG** chatbot for YouTube videos built with **Python**, **pure LangChain LCEL (NO LangGraph)**, **FastAPI**, **Streamlit**, **ChromaDB**, **BM25**, **Hugging Face free embeddings**, and **Google Gemini free tier**.

Designed as a clean, portfolio-ready GenAI engineering project with timestamped citations, Reciprocal Rank Fusion (RRF), multi-turn conversation memory, video-scoped filtering, and a live side-by-side retriever comparison tool.

---

## Architecture

```mermaid
flowchart LR
    UI["Streamlit Frontend"] -->|HTTP / JSON| API["FastAPI Backend"]
    API --> ING["YouTube Transcript Ingestion<br/>(oEmbed + timestamped chunker)"]
    ING --> EMB["Hugging Face Embeddings<br/>(Inference API / optional local)"]
    EMB --> CHROMA["ChromaDB Vector Store<br/>(Dense Cosine Search)"]
    ING --> BM25["BM25Okapi Corpus<br/>(Persistent Atomic JSON)"]

    API --> MEM["Sliding-Window Session Memory<br/>(LangChain HumanMessage / AIMessage)"]
    API --> LCEL["Pure LangChain LCEL Pipeline<br/>(NO LangGraph)"]
    LCEL --> COND["Follow-up Query Condenser<br/>(Skipped on Turn 1)"]
    COND --> HYB["HybridRRFRetriever<br/>(Custom LangChain BaseRetriever)"]
    CHROMA --> HYB
    BM25 --> HYB
    HYB --> RRF["Weighted Reciprocal Rank Fusion<br/>w_d/(k+r_d) + w_b/(k+r_b)"]
    RRF --> LLM["Google Gemini API<br/>(gemini-2.5-flash, Free Tier)"]
    LLM --> ANS["Grounded Answer + [S1] Timestamp Links<br/>+ Dense/BM25/RRF Diagnostics"]
```

---

## Why Hybrid Retrieval?

| Failure Mode | Dense Only (Embeddings) | Sparse Only (BM25) | **Hybrid (RRF)** |
| :--- | :---: | :---: | :---: |
| Semantic paraphrases & conceptual questions | Strong | Weak | **Strong** |
| Exact acronyms, error codes, product names (`E402`, `GPT-4`, `RRF`) | Often misses | Strong | **Strong** |
| Consensus ranking across semantic + lexical signals | No | No | **Yes (weighted RRF)** |

Each chunk returned by the API includes full provenance:
- `rrf_score`
- `dense_rank` & cosine `dense_score`
- `bm25_rank` & lexical `bm25_score`
- `retrieval_sources` (`["dense", "bm25"]`, `["dense"]`, or `["bm25"]`)
- Clickable deep-link timestamp (`https://www.youtube.com/watch?v=...&t=123s`)

---

## Tech Stack (100% Free Tier)

- **Backend**: FastAPI + Pydantic v2 + Uvicorn
- **LLM Orchestration**: Pure LangChain LCEL (`langchain-core`, custom `BaseRetriever`, `HumanMessage`/`AIMessage` memory) — **zero LangGraph**
- **LLM**: Google Gemini API (`gemini-2.5-flash` via `langchain-google-genai`, free tier)
- **Embeddings**: Hugging Face free Inference API (`sentence-transformers/all-MiniLM-L6-v2` via `langchain-huggingface`, batched with retry + local L2 normalization). Optional offline mode via `EMBEDDING_PROVIDER=huggingface_local` (`sentence-transformers`).
- **Dense Vector Store**: ChromaDB (persistent cosine HNSW index)
- **Sparse Keyword Index**: `rank-bm25` (`BM25Okapi` with technical-token-preserving regex tokenizer + atomic JSON persistence)
- **YouTube Ingestion**: `youtube-transcript-api` v1.x (manual -> auto-generated -> translated fallback) + YouTube oEmbed metadata
- **Frontend**: Streamlit (chat UI + video library + live RRF weight sliders + side-by-side retriever comparison tab)
- **Testing**: `pytest` + FastAPI `TestClient` (100% offline deterministic test suite)

---

## Quick Start

### 1. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 2. Configure Free API Keys

Copy `.env.example` to `.env`:

```powershell
Copy-Item .env.example .env
```

Fill in your two free keys:
1. **Google Gemini API Key** (free): https://aistudio.google.com/apikey -> `GOOGLE_API_KEY`
2. **Hugging Face Read Token** (free): https://huggingface.co/settings/tokens -> `HF_TOKEN`

> **Tip:** To run embeddings locally without calling the Hugging Face API, install `sentence-transformers` and set `EMBEDDING_PROVIDER=huggingface_local` in `.env`.

### 3. Run the FastAPI Backend

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

Or double-click `run_api.bat`. Open Swagger UI at **http://127.0.0.1:8000/docs**.

### 4. Run the Streamlit Frontend

In a second terminal:

```powershell
python -m streamlit run frontend\streamlit_app.py --server.port 8501
```

Or double-click `run_ui.bat`. Open **http://localhost:8501**.

---

## API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/v1/health` | Service status, chunk/video counts, key readiness flags |
| `POST` | `/api/v1/videos/ingest` | Parse YouTube URL, fetch transcript, chunk with timestamps, index in Chroma + BM25 |
| `GET` | `/api/v1/videos` | List all indexed videos and metadata |
| `GET` | `/api/v1/videos/{video_id}` | Get metadata for a specific indexed video |
| `DELETE` | `/api/v1/videos/{video_id}` | Delete a video from Chroma, BM25, and registry |
| `POST` | `/api/v1/retrieve` | Debug retrieval-only endpoint (zero Gemini quota cost) |
| `POST` | `/api/v1/chat` | Conversational Hybrid RAG query with inline `[S1]` citations & provenance |
| `GET` | `/api/v1/sessions/{session_id}` | Retrieve conversation history |
| `DELETE` | `/api/v1/sessions/{session_id}` | Clear conversation history |

---

## Running Tests

The test suite runs completely offline (deterministic embeddings, mock chat model, ephemeral Chroma):

```powershell
python -m pytest
```

---

## Project Structure

```text
├── app/
│   ├── config.py        # Pydantic Settings (.env loader & key validation)
│   ├── errors.py        # Domain exceptions mapped to HTTP status codes
│   ├── schemas.py       # Pydantic v2 API request/response schemas
│   ├── youtube.py       # URL parsing, oEmbed, transcript fetching, timestamp chunker
│   ├── embeddings.py    # Batched Hugging Face embeddings + retries + L2 norm
│   ├── retrieval.py     # Chroma + persistent BM25 + HybridRRFRetriever (BaseRetriever)
│   ├── memory.py        # Thread-safe bounded LangChain message memory store
│   ├── rag_chain.py     # Pure LangChain LCEL RAG pipeline (NO LangGraph)
│   ├── service.py       # Orchestration layer + JSON VideoRegistry
│   └── main.py          # FastAPI app, routes, CORS, lifespan, error handlers
├── frontend/
│   └── streamlit_app.py # Chat UI + library + live Hybrid vs Dense vs BM25 tab
├── tests/               # Unit & FastAPI TestClient integration tests
├── .env.example
├── requirements.txt
├── pytest.ini
├── run_api.bat
└── run_ui.bat
```

---

## Resume Bullet Ideas

- *Engineered a **Hybrid Retrieval RAG** YouTube Q&A platform using **Python, LangChain LCEL (without LangGraph), FastAPI, ChromaDB, BM25, Hugging Face embeddings, and Google Gemini**, combining dense semantic and sparse lexical search via a custom `BaseRetriever` implementing weighted **Reciprocal Rank Fusion (RRF)**.*
- *Designed a timestamp-preserving transcript ingestion pipeline with atomic dual-index persistence (ChromaDB + BM25 JSON corpus), idempotent re-indexing, video-scoped metadata filtering, and clickable YouTube citation deep links.*
- *Built a decoupled REST API with Pydantic v2 validation, structured error handling, sliding-window session memory, turn-aware query condensation (halving first-turn LLM calls), and a Streamlit evaluation UI for side-by-side **Hybrid vs. Dense vs. BM25** comparison.*
- *Verified ingestion, RRF fusion math, persistence, LCEL chaining, and API lifecycle with an offline deterministic `pytest` suite.*
