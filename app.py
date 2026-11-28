import os
import re
import html
import hashlib
import tempfile
 
import streamlit as st
from langchain_community.document_loaders import (
    PyPDFLoader, TextLoader, Docx2txtLoader, CSVLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
 
# ───────────────────────── Config ─────────────────────────
# غيّري الـ LLM من هنا بس (ChatGroq / ChatOpenAI / Ollama...)
def build_llm():
    return ChatGoogleGenerativeAI(
        model=os.getenv("LLM_MODEL", "gemini-3.5-flash-lite"),
        temperature=0,
        max_retries=6,
    )
 
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 4
UPPER = 60   # فوق الرقم ده  => Correct
LOWER = 30   # تحت الرقم ده  => Not found (بعد إعادة الصياغة)
 
st.set_page_config(page_title="Corrective RAG", page_icon="🌸", layout="wide")
 
# ───────────────────────── Design ─────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,700&family=Figtree:wght@400;500;600&display=swap');
 
:root{
  --petal:#FFE8F0; --blush:#FFC8DB; --rose:#FF5C9A;
  --berry:#C2185B; --plum:#4A0D2E; --mist:#FFF7FA;
}
html, body, [class*="css"], .stApp{ font-family:'Figtree',sans-serif; color:var(--plum); }
.stApp{ background:
  radial-gradient(900px 500px at 85% -10%, #FFD3E3 0%, transparent 60%),
  var(--mist); }
header[data-testid="stHeader"]{ background:transparent; }
#MainMenu, footer{ visibility:hidden; }
 
/* Hero */
.hero h1{ font-family:'Fraunces',serif; font-weight:700; font-size:3.6rem; line-height:1;
  margin:.2rem 0 .6rem; letter-spacing:-.02em; color:var(--plum); }
.hero h1 span{ color:var(--rose); font-style:italic; }
.hero p{ font-size:1.05rem; max-width:44rem; color:#7a3a57; margin:0 0 1.2rem; }
.steps{ display:flex; gap:.5rem; flex-wrap:wrap; margin-bottom:1.4rem; }
.step{ background:white; border:1.5px solid var(--blush); border-radius:999px;
  padding:.3rem .9rem; font-size:.85rem; font-weight:500; color:var(--berry); }
 
/* Sidebar */
section[data-testid="stSidebar"]{
  background:linear-gradient(180deg,#FFD9E6 0%,#FFB6D0 100%);
  border-right:2px solid var(--rose); }
section[data-testid="stSidebar"] h3{ font-family:'Fraunces',serif; color:var(--plum); margin-bottom:.2rem; }
[data-testid="stFileUploaderDropzone"]{ background:rgba(255,255,255,.65);
  border:2px dashed var(--berry); border-radius:18px; }
[data-testid="stFileUploaderDropzone"] button{ background:var(--berry); color:white; border:none; border-radius:10px; }
 
/* Sources + relevance ring */
.src{ display:flex; gap:.8rem; align-items:center; background:white; border-radius:16px;
  padding:.7rem .8rem; margin-bottom:.6rem; border:1.5px solid var(--blush); }
.ring{ --p:0; flex:0 0 54px; height:54px; border-radius:50%;
  background:conic-gradient(var(--berry) calc(var(--p)*1%), #F8D5E2 0);
  display:grid; place-items:center; position:relative; }
.ring::before{ content:""; position:absolute; inset:6px; background:white; border-radius:50%; }
.ring b{ position:relative; font-size:.78rem; color:var(--berry); }
.src .name{ font-weight:600; font-size:.9rem; word-break:break-word; }
.src .meta{ font-size:.75rem; color:#9a5a75; }
.empty{ background:rgba(255,255,255,.55); border-radius:16px; padding:.9rem; font-size:.88rem; color:var(--plum); }
 
/* Verdict chip */
.chip{ display:inline-block; border-radius:999px; padding:.2rem .8rem; font-size:.8rem;
  font-weight:600; margin-bottom:.4rem; }
.chip.ok{ background:var(--berry); color:white; }
.chip.fix{ background:var(--rose); color:white; }
.chip.warn{ background:var(--blush); color:var(--plum); }
.chip.no{ background:white; color:var(--berry); border:1.5px solid var(--berry); }
.rewrite{ font-size:.82rem; color:#9a5a75; margin-bottom:.4rem; }
 
/* Chat */
[data-testid="stChatMessage"]{ background:white; border:1.5px solid var(--blush);
  border-radius:20px; padding:1rem 1.2rem; }
[data-testid="stChatInput"] textarea{ border-radius:16px; }
[data-testid="stChatInput"]{ border:2px solid var(--rose); border-radius:18px; }
</style>
""", unsafe_allow_html=True)
 
# ───────────────────────── RAG helpers ─────────────────────────
@st.cache_resource(show_spinner=False)
def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBED_MODEL, encode_kwargs={"normalize_embeddings": True}
    )
 
@st.cache_resource(show_spinner=False)
def get_llm():
    return build_llm()
 
LOADERS = {".pdf": PyPDFLoader, ".txt": TextLoader, ".docx": Docx2txtLoader, ".csv": CSVLoader}
 
def load_files(files):
    docs = []
    with tempfile.TemporaryDirectory() as tmp:
        for f in files:
            ext = os.path.splitext(f.name)[1].lower()
            path = os.path.join(tmp, f.name)
            with open(path, "wb") as out:
                out.write(f.getbuffer())
            kwargs = {"encoding": "utf-8"} if ext in (".txt", ".csv") else {}
            for d in LOADERS[ext](path, **kwargs).load():
                d.metadata["source"] = f.name
                docs.append(d)
    return docs
 
def build_store(files):
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=800, chunk_overlap=120
    ).split_documents(load_files(files))
    name = "crag_" + hashlib.md5("".join(f.name + str(f.size) for f in files).encode()).hexdigest()[:10]
    return Chroma.from_documents(
        chunks, get_embeddings(), collection_name=name,
        collection_metadata={"hnsw:space": "cosine"},
    )
 
def to_pct(sim):
    # cosine similarity عادةً بين 0.15 (مش مرتبط) و 0.65 (مرتبط جداً) مع MiniLM
    return round(max(0.0, min(1.0, (sim - 0.15) / 0.50)) * 100)
 
def retrieve(store, query):
    res = store.similarity_search_with_relevance_scores(query, k=TOP_K)
    return [(d, to_pct(s)) for d, s in res]
def as_text(msg):
    c = msg.content
    if isinstance(c, str):
        return c.strip()
    parts = []
    for p in c:
        if isinstance(p, str):
            parts.append(p)
        elif isinstance(p, dict) and p.get("type") == "text":
            parts.append(p.get("text", ""))
    return "".join(parts).strip()
def rewrite_query(llm, question):
    msg = ("Rewrite the question as a short, keyword-rich search query for a document "
           "retrieval system. Keep the original language. Return only the query.\n\n"
           f"Question: {question}")
    return as_text(llm.invoke(msg))    
 
def generate(llm, question, docs):
    context = "\n\n".join(d.page_content for d, _ in docs)
    prompt = ("Answer the question using ONLY the context below. If the context is not "
              "enough, say so. Reply in the same language as the question.\n\n"
              f"Context:\n{context}\n\nQuestion: {question}")
    return as_text(llm.invoke(prompt))
 
def merge(a, b):
    best = {}
    for d, p in a + b:
        key = (d.metadata.get("source"), d.page_content[:80])
        if key not in best or p > best[key][1]:
            best[key] = (d, p)
    return sorted(best.values(), key=lambda x: -x[1])
 
def crag(question, store, llm):
    docs = retrieve(store, question)
    best = max((p for _, p in docs), default=0)
    rewritten = None
 
    if best >= UPPER:
        verdict = ("Correct", "ok")
    else:
        rewritten = rewrite_query(llm, question)
        docs = merge(docs, retrieve(store, rewritten))
        best = max((p for _, p in docs), default=0)
        if best >= UPPER:
            verdict = ("Corrected", "fix")
        elif best >= LOWER:
            verdict = ("Ambiguous", "warn")
        else:
            verdict = ("Not found", "no")
 
    kept = [(d, p) for d, p in docs if p >= LOWER]
    if verdict[0] == "Not found" or not kept:
        answer = "I couldn't find this in your files. Try rephrasing, or upload a file that covers it."
    else:
        answer = generate(llm, question, kept)
    return {"answer": answer, "verdict": verdict, "rewritten": rewritten,
            "sources": [(d.metadata.get("source", "?"), d.metadata.get("page"), p) for d, p in docs]}
 
# ───────────────────────── Sidebar ─────────────────────────
with st.sidebar:
    st.markdown("### Your files")
    files = st.file_uploader(
        "Upload PDF, DOCX, TXT or CSV", type=["pdf", "docx", "txt", "csv"],
        accept_multiple_files=True, label_visibility="collapsed",
    )
    st.markdown("### Sources")
    sources_box = st.empty()
 
# ───────────────────────── State ─────────────────────────
st.session_state.setdefault("messages", [])
st.session_state.setdefault("last_sources", [])
st.session_state.setdefault("store_key", None)
 
if files:
    key = tuple((f.name, f.size) for f in files)
    if st.session_state.store_key != key:
        with st.spinner("Reading your files…"):
            st.session_state.store = build_store(files)
            st.session_state.store_key = key
            st.session_state.messages = []
            st.session_state.last_sources = []
 
# ───────────────────────── Main ─────────────────────────
st.markdown("""
<div class="hero">
  <h1>Corrective <span>RAG</span></h1>
  <p>Ask your documents anything. Every answer is checked against its sources, and if the first search is weak, the question is rewritten and tried again.</p>
  <div class="steps">
    <div class="step">Retrieve</div><div class="step">Grade relevance</div>
    <div class="step">Rewrite if weak</div><div class="step">Answer</div>
  </div>
</div>
""", unsafe_allow_html=True)
 
def chip(verdict, rewritten):
    label, cls = verdict
    out = f'<span class="chip {cls}">{label}</span>'
    if rewritten:
        out += f'<div class="rewrite">Searched again as: {html.escape(rewritten)}</div>'
    return out
 
for m in st.session_state.messages:
    with st.chat_message(m["role"], avatar="🌸" if m["role"] == "assistant" else "🙋‍♀️"):
        if m["role"] == "assistant":
            st.markdown(chip(m["verdict"], m["rewritten"]), unsafe_allow_html=True)
        st.markdown(m["content"])
 
question = st.chat_input("Ask about your files…" if files else "Upload a file from the sidebar first")
 
if question:
    if not files:
        st.warning("Upload at least one file in the sidebar to start.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user", avatar="🙋‍♀️"):
            st.markdown(question)
        with st.chat_message("assistant", avatar="🌸"):
            with st.spinner("Retrieving and grading…"):
                r = crag(question, st.session_state.store, get_llm())
            st.markdown(chip(r["verdict"], r["rewritten"]), unsafe_allow_html=True)
            st.markdown(r["answer"])
        st.session_state.messages.append({
            "role": "assistant", "content": r["answer"],
            "verdict": r["verdict"], "rewritten": r["rewritten"],
        })
        st.session_state.last_sources = r["sources"]
 
# ───────────────────────── Sources panel (renders last) ─────────────────────────
def sources_html(sources):
    if not sources:
        return '<div class="empty">Sources and relevance scores will appear here after your first question.</div>'
    seen, cards = set(), []
    for name, page, pct in sources:
        k = (name, page)
        if k in seen:
            continue
        seen.add(k)
        pg = f"page {int(page) + 1}" if isinstance(page, int) else "full file"
        cards.append(
            f'<div class="src"><div class="ring" style="--p:{pct}"><b>{pct}%</b></div>'
            f'<div><div class="name">{html.escape(name)}</div><div class="meta">{pg}</div></div></div>'
        )
    return "".join(cards)
 
sources_box.markdown(sources_html(st.session_state.last_sources), unsafe_allow_html=True)
 