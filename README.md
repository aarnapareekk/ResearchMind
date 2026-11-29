# 🔬 ResearchMind

A **Multimodal Agentic RAG** system for querying research papers using text, figures, and tables — powered by Groq (LLaMA 3), Pinecone, CLIP, and SentenceTransformer.

---

## What It Does

- Upload research papers (PDF) via API
- Ask natural language questions about them
- Get answers backed by retrieved text chunks, figures, and tables
- Multi-agent pipeline: Planner → Retrieval → Reasoning → Analysis → Critic → Response

---

## Tech Stack

| Layer | Technology |
|---|---|
| LLM | Groq API (LLaMA 3.1 8B) |
| Embeddings | SentenceTransformer (`all-MiniLM-L6-v2`) |
| Image Embeddings | CLIP (`ViT-B/32`) |
| Vector Store | Pinecone (text + tables + figures) |
| Orchestration | LangGraph |
| API | FastAPI |
| UI | Streamlit |
| PDF Parsing | PyMuPDF + pdfplumber |

---

## Project Structure

```
ResearchMind/
├── api/
│   ├── main.py                  # FastAPI app entry point
│   ├── routes.py                # /query, /ingest, /ingest/batch, /papers
│   ├── schemas_api.py           # Pydantic request/response models
│   └── services/
│       ├── research_service.py  # Query pipeline orchestration
│       └── ingest_service.py    # PDF ingestion service
├── app/
│   ├── agents/                  # Planner, Retrieval, Reasoning, Comparison, Gap, Critic, Response
│   ├── llm/
│   │   ├── gemini_client.py     # Groq LLM client (GroqClient + GeminiClient alias)
│   │   ├── embeddings.py        # SentenceTransformer embeddings
│   │   └── clip_embedder.py     # CLIP image/text embeddings
│   ├── ingestion/               # PDF text, image, table extraction
│   ├── retrieval/
│   │   └── retriever.py         # Hybrid multimodal retriever
│   ├── vectorstore/
│   │   ├── pinecone_store.py    # Text + table vectors (384-dim)
│   │   └── pinecone_store_clip.py # Figure vectors (512-dim CLIP)
│   ├── prompts/                 # Planner prompt
│   └── workflows/
│       ├── graph.py             # LangGraph pipeline
│       └── state.py             # Graph state definition
├── User_interface/
│   ├── app.py                   # Streamlit UI
│   ├── components/              # Figures, Tables, Sources renderers
│   └── styles/main.css          # Dark theme CSS
├── data/
│   ├── papers/                  # PDF files
│   ├── images/                  # Extracted figures
│   └── tables/                  # Extracted tables
├── ingest_clip.py               # CLIP figure ingestion script
├── requirements.txt
├── .env                         # API keys (never commit this)
└── ecosystem.config.js          # PM2 config for deployment
```

---

## Local Setup

### 1. Clone the repo

```bash
git clone https://github.com/YOUR_USERNAME/ResearchMind.git
cd ResearchMind
```

### 2. Create virtual environment

```bash
python -m venv myenv

# Windows
myenv\Scripts\activate

# Mac/Linux
source myenv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Create `.env` file

```
GROQ_API_KEY=your_groq_api_key
PINECONE_API_KEY=your_pinecone_api_key
PINECONE_INDEX_NAME=rag-index
PINECONE_CLIP_INDEX_NAME=rag-clip-index
```

### 5. Run the API

```bash
# From project root
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

### 6. Run the UI

```bash
# From project root (new terminal)
streamlit run User_interface/app.py
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/query` | Ask a question about ingested papers |
| `POST` | `/ingest` | Upload and ingest a single PDF |
| `POST` | `/ingest/batch` | Upload and ingest multiple PDFs |
| `GET` | `/papers` | List all ingested papers |
| `GET` | `/health` | Health check |
| `GET` | `/docs` | Interactive API docs (Swagger UI) |

### Query example

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is multi-head attention?", "top_k": 5}'
```

### Ingest a paper

```bash
curl -X POST http://localhost:8000/ingest \
  -F "file=@paper.pdf"
```

### Ingest multiple papers

```bash
curl -X POST http://localhost:8000/ingest/batch \
  -F "files=@paper1.pdf" \
  -F "files=@paper2.pdf"
```

---

## Pinecone Setup

Create two indexes in [pinecone.io](https://pinecone.io):

| Index Name | Dimensions | Metric | Used For |
|---|---|---|---|
| `rag-index` | 384 | cosine | Text chunks + Tables |
| `rag-clip-index` | 512 | cosine | Figures (CLIP) |

---

## Multi-Agent Pipeline

```
User Query
    ↓
Planner Agent        → decides which agents to run
    ↓
Retrieval Node       → Text + Figure + Table retrieval (parallel)
    ↓
Reasoning Agent      → generates evidence-based answer
    ↓
Analysis Node        → Comparison + Gap Analysis (if needed, parallel)
    ↓
Critic Agent         → quality check (skipped for simple queries)
    ↓
Response Agent       → final polished answer
```

---

## Deployment on Hugging Face Spaces (Free)

### 1. Create a Space
- Go to [huggingface.co/new-space](https://huggingface.co/new-space)
- SDK: **Docker**
- Visibility: Public

### 2. Add Secrets
In Space Settings → Secrets, add:
```
GROQ_API_KEY
PINECONE_API_KEY
PINECONE_INDEX_NAME
PINECONE_CLIP_INDEX_NAME
```

### 3. Add `Dockerfile` to project root

```dockerfile
FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx libglib2.0-0 libsm6 \
    libxext6 libxrender-dev libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN mkdir -p data/papers data/images data/tables data/processed

EXPOSE 7860

COPY start.sh .
RUN chmod +x start.sh
CMD ["./start.sh"]
```

### 4. Add `start.sh` to project root

```bash
#!/bin/bash
uvicorn api.main:app --host 0.0.0.0 --port 7860 &
sleep 5
streamlit run User_interface/app.py \
    --server.port 8501 \
    --server.address 0.0.0.0 \
    --server.headless true
```

### 5. Update `API_BASE` in `User_interface/app.py`

```python
API_BASE = "https://YOUR_HF_USERNAME-researchmind.hf.space"
```

### 6. Push to HF Space

```bash
git remote add space https://huggingface.co/spaces/YOUR_HF_USERNAME/researchmind
git push space main
```

---

## Environment Variables

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | ✅ | Groq API key for LLaMA 3 |
| `PINECONE_API_KEY` | ✅ | Pinecone vector DB key |
| `PINECONE_INDEX_NAME` | ✅ | Name of text/table index (`rag-index`) |
| `PINECONE_CLIP_INDEX_NAME` | ✅ | Name of CLIP figure index (`rag-clip-index`) |
| `HF_TOKEN` | ❌ | HuggingFace token for higher rate limits |

---

## Get API Keys

- **Groq:** [console.groq.com](https://console.groq.com) — free
- **Pinecone:** [pinecone.io](https://pinecone.io) — free tier available

---

## License

MIT
