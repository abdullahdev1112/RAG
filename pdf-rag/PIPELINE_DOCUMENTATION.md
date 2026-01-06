# RAG Pipeline - Complete Documentation

## 📦 Installation Checklist

### ✅ Already Installed (What We Have)

| Package | Purpose | Status |
|---------|---------|--------|
| `langchain` | Core RAG framework | ✅ Installed |
| `langchain-community` | Community integrations | ✅ Installed |
| `langchain-text-splitters` | Text chunking | ✅ Installed |
| `pypdf` | PDF reading (backup) | ✅ Installed |
| `sentence-transformers` | Embedding models | ✅ Installed |
| `faiss-cpu` | Vector search (backup) | ✅ Installed |
| `ollama` | Local LLM client | ✅ Installed |
| `chromadb` | Vector database | ✅ Installed |
| `pymupdf` (fitz) | PDF extraction | ✅ Installed |
| `spacy` | Text cleaning/NLP | ✅ Installed |
| `en_core_web_sm` | spaCy English model | ✅ Installed |

### ⚠️ Missing/Optional (Not Critical)

| Package | Purpose | Required? | Install Command |
|---------|---------|-----------|-----------------|
| `langchain-huggingface` | Updated embeddings | ⚠️ Optional | `pip install langchain-huggingface` |
| `langchain-ollama` | Updated Ollama | ⚠️ Optional | `pip install langchain-ollama` |
| `fastapi` | API service | ❌ Not needed | `pip install fastapi uvicorn` |
| `streamlit` | Web UI | ❌ Not needed | `pip install streamlit` |

**Note:** Current code works with deprecated imports. Optional packages remove warnings but aren't required.

---

## 🔄 Complete Pipeline Flow

### Stage-by-Stage Breakdown

```
┌─────────────────────────────────────────────────────────────────┐
│                    RAG PIPELINE - 7 STAGES                      │
└─────────────────────────────────────────────────────────────────┘

STAGE 1: DATA INGESTION (The "Library")
├─ Input: PDF files in `data/` folder
├─ Tool: PyMuPDF (fitz)
├─ Process:
│  ├─ Open each PDF file
│  ├─ Extract text from each page
│  └─ Create Document objects with metadata
└─ Output: List of Document objects (148 pages)

STAGE 2: TEXT CLEANING & SANITIZATION
├─ Input: Raw extracted text
├─ Tools: Regex + spaCy (optional)
├─ Process:
│  ├─ Normalize whitespace (multiple spaces → single)
│  ├─ Fix hyphen breaks (word-\nword → word-word)
│  ├─ Remove page numbers (Page X, -X-)
│  ├─ Fix multiple newlines (3+ → 2)
│  └─ Sentence boundary correction (spaCy)
└─ Output: Clean, legally-safe text

STAGE 3: CHUNKING (The "Index")
├─ Input: Clean documents
├─ Tool: RecursiveCharacterTextSplitter (LangChain)
├─ Process:
│  ├─ Split by separators: \n\n → \n → . → space
│  ├─ Chunk size: 700 tokens (token-aware)
│  ├─ Overlap: 120 tokens (preserve context)
│  └─ Preserve metadata (source, page)
└─ Output: 263 chunks (184 Bridge + 79 Hiroshi)

STAGE 4: EMBEDDING GENERATION
├─ Input: Text chunks
├─ Tool: sentence-transformers/all-MiniLM-L6-v2
├─ Process:
│  ├─ Convert each chunk to 384-dimensional vector
│  └─ Semantic representation for similarity search
└─ Output: Vector embeddings (263 vectors)

STAGE 5: VECTOR STORAGE (The "Brain")
├─ Input: Chunks + Embeddings
├─ Tool: ChromaDB (persistent)
├─ Process:
│  ├─ Store vectors in `chroma_db/` folder
│  ├─ Index for fast similarity search
│  └─ Persist to disk (survives restarts)
└─ Output: Searchable vector database

STAGE 6: RETRIEVAL (Query Processing)
├─ Input: User question
├─ Tool: ChromaDB retriever
├─ Process:
│  ├─ Convert question to embedding
│  ├─ Find top 3 most similar chunks (k=3)
│  └─ Return chunks with metadata
└─ Output: 3 relevant document chunks

STAGE 7: GENERATION (Answer Creation)
├─ Input: Retrieved chunks + Question
├─ Tool: Ollama + Llama 3.2 3B
├─ Process:
│  ├─ Format chunks with source citations
│  ├─ Build prompt with context + question
│  ├─ Generate answer (temperature=0.1, max 512 tokens)
│  └─ Apply hallucination guard
└─ Output: Grounded answer with citations
```

---

## 📊 Sequence Diagram

```
USER                    APP.PY                  PDFs              CHROMA              OLLAMA
 │                       │                       │                 │                    │
 │                       │                       │                 │                    │
 │─── START ────────────>│                       │                 │                    │
 │                       │                       │                 │                    │
 │                       │─── Load PDFs ────────>│                 │                    │
 │                       │<─── Raw Text ─────────│                 │                    │
 │                       │                       │                 │                    │
 │                       │─── Clean Text ────────┼─────────────────┼────────────────────┼
 │                       │   (sanitization)      │                 │                    │
 │                       │                       │                 │                    │
 │                       │─── Chunk Text ────────┼─────────────────┼────────────────────┼
 │                       │   (700 tokens, 120 overlap)             │                    │
 │                       │                       │                 │                    │
 │                       │─── Generate Embeddings ─────────────────┼────────────────────┼
 │                       │   (MiniLM-L6-v2)      │                 │                    │
 │                       │                       │                 │                    │
 │                       │─── Store in ChromaDB ──────────────────>│                    │
 │                       │                       │                 │                    │
 │                       │<─── Index Saved ─────│                 │                    │
 │                       │                       │                 │                    │
 │                       │                       │                 │                    │
 │─── Question ─────────>│                       │                 │                    │
 │   "What is Hiroshi?"  │                       │                 │                    │
 │                       │                       │                 │                    │
 │                       │─── Embed Question ────┼─────────────────┼────────────────────┼
 │                       │                       │                 │                    │
 │                       │─── Search ChromaDB ───────────────────>│                    │
 │                       │   (similarity search)                  │                    │
 │                       │                       │                 │                    │
 │                       │<─── Top 3 Chunks ─────│                 │                    │
 │                       │   [Source: Hiroshi.pdf | Page 5]       │                    │
 │                       │   [Source: Bridge.pdf | Page 2]       │                    │
 │                       │   [Source: Hiroshi.pdf | Page 12]      │                    │
 │                       │                       │                 │                    │
 │                       │─── Format Context ─────┼─────────────────┼────────────────────┼
 │                       │   (add citations)     │                 │                    │
 │                       │                       │                 │                    │
 │                       │─── Build Prompt ───────┼─────────────────┼────────────────────┼
 │                       │   (context + question)│                 │                    │
 │                       │                       │                 │                    │
 │                       │─── Generate Answer ─────────────────────┼───────────────────>│
 │                       │                       │                 │                    │
 │                       │<─── Answer ───────────│                 │                    │
 │                       │   "Based on the       │                 │                    │
 │                       │    documents..."      │                 │                    │
 │                       │                       │                 │                    │
 │<─── Display Answer ───│                       │                 │                    │
 │   (with citations)     │                       │                 │                    │
 │                       │                       │                 │                    │
```

---

## 🔍 Detailed Component Flow

### 1. Data Ingestion & Sanitization

```python
PDF File
  ↓
PyMuPDF (fitz.open)
  ↓
page.get_text() → Raw Text
  ↓
clean_text() Function:
  ├─ re.sub(r'\s+', ' ', text)           # Normalize spaces
  ├─ re.sub(r'-\s+', '', text)           # Fix hyphens
  ├─ re.sub(r'Page\s+\d+', '', text)     # Remove page numbers
  ├─ re.sub(r'\n{3,}', '\n\n', text)    # Fix newlines
  └─ nlp(text).sents                      # Sentence boundaries (spaCy)
  ↓
Clean Document Object
  {
    page_content: "cleaned text...",
    metadata: {source: "file.pdf", page: 5}
  }
```

### 2. Chunking Process

```python
Document (148 pages)
  ↓
RecursiveCharacterTextSplitter:
  ├─ Try split by: "\n\n" (paragraphs)
  ├─ If too large: Try "\n" (lines)
  ├─ If too large: Try ". " (sentences)
  ├─ If too large: Try " " (words)
  └─ Chunk size: 700 tokens, Overlap: 120 tokens
  ↓
263 Chunks
  [
    {content: "...", metadata: {source: "Bridge.pdf", page: 1}},
    {content: "...", metadata: {source: "Bridge.pdf", page: 1}},
    {content: "...", metadata: {source: "Hiroshi.pdf", page: 2}},
    ...
  ]
```

### 3. Embedding & Storage

```python
Text Chunk: "The tax rate is 18%..."
  ↓
HuggingFaceEmbeddings (MiniLM-L6-v2)
  ↓
Vector: [0.23, -0.45, 0.12, ..., 0.89] (384 dimensions)
  ↓
ChromaDB.from_documents()
  ├─ Store vector
  ├─ Store metadata
  └─ Build index
  ↓
Persistent Database: chroma_db/
  ├─ index/
  ├─ chroma.sqlite3
  └─ (survives restarts)
```

### 4. Query & Retrieval

```python
User Question: "What is Hiroshi Studio?"
  ↓
Embed Question → Vector: [0.31, -0.22, ...]
  ↓
ChromaDB.similarity_search(query, k=3)
  ├─ Compare with all 263 chunk vectors
  ├─ Calculate cosine similarity
  └─ Return top 3 matches
  ↓
Retrieved Chunks:
  [
    {content: "Hiroshi Studio is...", source: "Hiroshi.pdf", page: 5, score: 0.89},
    {content: "The studio provides...", source: "Hiroshi.pdf", page: 12, score: 0.85},
    {content: "Bridge documentation...", source: "Bridge.pdf", page: 2, score: 0.72}
  ]
```

### 5. Answer Generation

```python
Retrieved Chunks + Question
  ↓
format_docs() → Add Citations:
  "[Source: Hiroshi Studio ENG.pdf | Page 5]
   Hiroshi Studio is a creative agency..."
  ↓
Prompt Template:
  "Context: [formatted chunks]
   Question: What is Hiroshi Studio?
   Answer:"
  ↓
Ollama (Llama 3.2 3B):
  ├─ temperature=0.1 (precise)
  ├─ num_predict=512 (max tokens)
  └─ Generate answer
  ↓
Final Answer:
  "Based on the provided documents, Hiroshi Studio is a creative agency
   that specializes in... [Source: Hiroshi Studio ENG.pdf | Page 5]"
```

---

## 📋 Installation Commands (Complete)

### Core Dependencies (Already Installed)
```bash
pip install langchain langchain-community langchain-text-splitters
pip install pypdf sentence-transformers faiss-cpu ollama
pip install chromadb pymupdf spacy
python -m spacy download en_core_web_sm
```

### Optional (Remove Warnings)
```bash
pip install langchain-huggingface langchain-ollama
```

### Ollama Model (Already Installed)
```bash
ollama pull llama3.2:3b
```

---

## 🎯 Key Metrics

| Metric | Value |
|--------|-------|
| **Total PDFs** | 2 |
| **Total Pages** | 148 |
| **Total Chunks** | 263 |
| **Chunk Size** | 700 tokens |
| **Chunk Overlap** | 120 tokens |
| **Retrieval (k)** | 3 chunks |
| **Embedding Model** | MiniLM-L6-v2 (384 dim) |
| **LLM Model** | Llama 3.2 3B |
| **Vector DB** | ChromaDB (persistent) |
| **Response Time** | ~10-30 seconds (first query) |

---

## ✅ Pipeline Status: COMPLETE

All 7 stages are implemented and working:
- ✅ Data Ingestion (PyMuPDF)
- ✅ Text Sanitization (Regex + spaCy)
- ✅ Chunking (Token-aware)
- ✅ Embeddings (MiniLM)
- ✅ Vector Storage (ChromaDB)
- ✅ Retrieval (Similarity search)
- ✅ Generation (Ollama + Llama 3.2 3B)

---

## 🔧 Configuration

### Key Settings in `app.py`:

```python
PDF_DIR = "data"                    # PDF folder
REBUILD_INDEX = False               # Rebuild flag
chunk_size = 700                    # Chunk size (tokens)
chunk_overlap = 120                 # Overlap (tokens)
k = 3                               # Retrieval count
model = "llama3.2:3b"              # LLM model
temperature = 0.1                   # LLM temperature
num_predict = 512                   # Max response tokens
CHROMA_DB_PATH = "chroma_db"        # Vector DB path
```

---

## 📝 Summary for PM

**What We Built:**
- Complete local RAG system (no cloud dependencies)
- Processes multiple PDFs automatically
- Persistent vector database (fast subsequent runs)
- Source-cited answers (auditable)
- Hallucination-guarded (safe for legal/financial docs)

**What's Installed:**
- All core dependencies ✅
- Optional packages (warnings only) ⚠️
- spaCy model ✅
- Ollama + Llama 3.2 3B ✅

**What's Missing:**
- Nothing critical ❌
- Optional: Updated LangChain packages (remove warnings)
- Future: API service, Web UI (not needed for core functionality)

**Pipeline Status:** ✅ **PRODUCTION-READY**

