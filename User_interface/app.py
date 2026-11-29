import os
import streamlit as st
import requests

from components.figures import render_figures
from components.tables  import render_tables
from components.sources import render_sources

API_BASE = "http://localhost:8000"

st.set_page_config(
    page_title="ResearchMind",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── CSS ──────────────────────────────────────────────────────────────
def _load_css():
    css_path = os.path.join(os.path.dirname(__file__), "styles", "main.css")
    with open(css_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

_load_css()


# ── API helpers ──────────────────────────────────────────────────────
def call_query(query: str) -> dict | None:
    try:
        r = requests.post(f"{API_BASE}/query", json={"query": query, "top_k": 5}, timeout=120)
        r.raise_for_status()
        return r.json()
    except requests.exceptions.ConnectionError:
        st.error("Cannot connect to the API. Make sure FastAPI is running on port 8000.")
    except requests.exceptions.Timeout:
        st.error("Request timed out. The pipeline is taking too long to respond.")
    except requests.exceptions.HTTPError as e:
        st.error(f"API error {e.response.status_code}: {e.response.json().get('detail', str(e))}")
    except Exception as e:
        st.error(f"Unexpected error: {e}")
    return None


def call_ingest(file) -> dict | None:
    try:
        r = requests.post(
            f"{API_BASE}/ingest",
            files={"file": (file.name, file, "application/pdf")},
            timeout=300
        )
        r.raise_for_status()
        return r.json()
    except requests.exceptions.Timeout:
        st.error("Ingestion timed out.")
    except requests.exceptions.HTTPError as e:
        st.error(f"Ingestion failed: {e.response.json().get('detail', str(e))}")
    except Exception as e:
        st.error(f"Unexpected error: {e}")
    return None


def fetch_papers() -> list:
    try:
        r = requests.get(f"{API_BASE}/papers", timeout=10)
        r.raise_for_status()
        return r.json().get("papers", [])
    except Exception:
        return []


# ── Sidebar ──────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📤 Upload Papers")

    uploaded_files = st.file_uploader(
        "Upload PDF(s)",
        type=["pdf"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )

    if uploaded_files:
        if st.button("Ingest Papers", use_container_width=True):
            for f in uploaded_files:
                with st.spinner(f"Ingesting {f.name}..."):
                    result = call_ingest(f)
                if result:
                    st.success(
                        f"✅ **{result['paper']}**  \n"
                        f"Chunks: {result['text_chunks']} · "
                        f"Images: {result['images']} · "
                        f"Tables: {result['tables']}"
                    )

    st.markdown("---")
    st.markdown("### 📚 Ingested Papers")

    if st.button("🔄 Refresh", use_container_width=True):
        st.session_state["papers"] = fetch_papers()

    if "papers" not in st.session_state:
        st.session_state["papers"] = fetch_papers()

    papers = st.session_state["papers"]
    if papers:
        for p in papers:
            st.markdown(f"<span class='source-chip'>📄 {p}</span>", unsafe_allow_html=True)
    else:
        st.caption("No papers ingested yet.")

    st.markdown("---")
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state["history"] = []
        st.rerun()


# ── Header ───────────────────────────────────────────────────────────
st.markdown("""
<div style='text-align: center; padding: 40px 0 32px 0;'>
    <h1 style='font-size: 42px; font-weight: 800; color: #ffffff; margin-bottom: 8px;'>
        🔬 ResearchMind
    </h1>
    <p style='color: #94a3b8; font-size: 17px;'>
        Multimodal RAG · Ask questions about your research papers
    </p>
</div>
""", unsafe_allow_html=True)


# ── Search bar ───────────────────────────────────────────────────────
col_input, col_button = st.columns([5, 1])

with col_input:
    query = st.text_input(
        label="query",
        placeholder="Ask anything — e.g. What is multi-head attention?",
        label_visibility="collapsed",
    )

with col_button:
    search_clicked = st.button("Search", use_container_width=True)


# ── Session state ─────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state["history"] = []


# ── Handle search ─────────────────────────────────────────────────────
if search_clicked and query.strip():
    with st.spinner("Retrieving and generating answer..."):
        data = call_query(query.strip())
    if data:
        st.session_state["history"].append({"query": query.strip(), "data": data})

elif search_clicked and not query.strip():
    st.warning("Please enter a question before searching.")


# ── Render history ────────────────────────────────────────────────────
if st.session_state["history"]:
    for item in reversed(st.session_state["history"]):
        q    = item["query"]
        data = item["data"]

        st.markdown(
            f"<div style='background:#1e2130; border-left:3px solid #2563eb; "
            f"border-radius:8px; padding:12px 16px; margin:24px 0 8px 0; "
            f"color:#93c5fd; font-weight:500;'>🧑‍💻 {q}</div>",
            unsafe_allow_html=True,
        )

        st.markdown("<div class='section-header'>💡 Answer</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='answer-box'>{data['answer']}</div>", unsafe_allow_html=True)

        render_figures(data.get("figures", []))
        render_tables(data.get("tables",  []))
        render_sources(data.get("sources", []))

        st.markdown("<hr style='border-color:#1e2130; margin:32px 0;'>", unsafe_allow_html=True)

else:
    st.markdown("""
    <div style='text-align:center; padding: 60px 0; color:#4b5563;'>
        <div style='font-size: 48px; margin-bottom: 16px;'>🔍</div>
        <div style='font-size: 16px;'>Enter a question above to search your research papers</div>
        <div style='font-size: 13px; margin-top: 8px; color:#374151;'>
            Searches text · figures · tables simultaneously
        </div>
    </div>
    """, unsafe_allow_html=True)
