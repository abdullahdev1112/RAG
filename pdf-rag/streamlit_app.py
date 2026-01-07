import streamlit as st
import sys
import os
from pathlib import Path

# Add parent directory to path to import from app.py
sys.path.insert(0, str(Path(__file__).parent))

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from collections import Counter
import fitz  # PyMuPDF
import spacy
import re
import csv
import hashlib
from typing import List, Set, Optional
import time

# Page configuration
st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for beautiful UI
st.markdown("""
    <style>
    .main-header {
        font-size: 3rem;
        font-weight: 700;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .answer-container {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        margin: 1rem 0;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .source-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.2);
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.85rem;
        margin: 0.2rem;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        font-weight: 600;
        border: none;
        border-radius: 10px;
        padding: 0.75rem;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
    .info-box {
        background: #f0f2f6;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #667eea;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Constants
DATA_DIR = "data"
MAX_CONTEXT_TOKENS = 3000
CHUNK_SIZE = 700
CHUNK_OVERLAP = 120
MAX_RETRIEVAL_CHUNKS = 5
CHROMA_DB_PATH = "chroma_db"

# Initialize spaCy
@st.cache_resource
def init_spacy():
    try:
        nlp = spacy.load("en_core_web_sm")
        return nlp, True
    except OSError:
        return None, False

nlp, spacy_available = init_spacy()

# Helper functions (same as app.py)
def clean_text(text: str) -> str:
    """Minimal, legally-safe text cleaning."""
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'-\s+', '', text)
    text = re.sub(r'Page\s+\d+', '', text, flags=re.IGNORECASE)
    text = re.sub(r'-\s*\d+\s*-', '', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    if spacy_available and nlp:
        try:
            doc = nlp(text)
            sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
            text = " ".join(sentences)
        except:
            pass
    
    return text.strip()

def load_csv_file(csv_path: str, file_name: str) -> List[Document]:
    """Load and process CSV file into Document objects."""
    documents = []
    try:
        with open(csv_path, 'r', encoding='utf-8', errors='ignore') as f:
            sample = f.read(1024)
            f.seek(0)
            sniffer = csv.Sniffer()
            delimiter = sniffer.sniff(sample).delimiter
            
            reader = csv.DictReader(f, delimiter=delimiter)
            rows = list(reader)
            
            if not rows:
                return documents
            
            for idx, row in enumerate(rows, 1):
                row_text = "\n".join([f"{key}: {value}" for key, value in row.items() if value])
                if row_text.strip():
                    documents.append(Document(
                        page_content=row_text,
                        metadata={"source": file_name, "row": idx, "file_type": "csv"}
                    ))
            
            if len(rows) > 0:
                headers = list(rows[0].keys())
                combined_text = f"CSV Data from {file_name}\n\n"
                combined_text += "Columns: " + ", ".join(headers) + "\n\n"
                combined_text += "Sample rows:\n"
                for idx, row in enumerate(rows[:10], 1):
                    row_text = " | ".join([f"{key}: {value}" for key, value in row.items() if value])
                    combined_text += f"Row {idx}: {row_text}\n"
                
                documents.append(Document(
                    page_content=combined_text,
                    metadata={"source": file_name, "file_type": "csv", "summary": True}
                ))
    except Exception as e:
        st.error(f"Error processing CSV {file_name}: {e}")
    
    return documents

def get_chunk_hash(doc: Document) -> str:
    """Generate a hash for a document chunk to detect duplicates."""
    normalized_content = re.sub(r'\s+', ' ', doc.page_content.strip().lower())
    metadata_str = f"{doc.metadata.get('source', '')}_{doc.metadata.get('page', '')}_{doc.metadata.get('row', '')}"
    hash_input = f"{normalized_content}_{metadata_str}"
    return hashlib.md5(hash_input.encode()).hexdigest()

def deduplicate_chunks(chunks: List[Document], verbose: bool = False) -> List[Document]:
    """Remove duplicate chunks based on content hash."""
    seen_hashes: Set[str] = set()
    unique_chunks = []
    
    for chunk in chunks:
        chunk_hash = get_chunk_hash(chunk)
        if chunk_hash not in seen_hashes:
            seen_hashes.add(chunk_hash)
            unique_chunks.append(chunk)
    
    return unique_chunks

# Initialize RAG system
@st.cache_resource
def initialize_rag_system(rebuild_index: bool = False):
    """Initialize the RAG system with documents and vector store."""
    
    # Load documents
    documents = []
    processed_files = set()
    
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR, exist_ok=True)
        return None, None, None, None, "No data directory found. Please add PDF or CSV files."
    
    # Process PDF files
    for file in os.listdir(DATA_DIR):
        if file.endswith(".pdf"):
            pdf_path = os.path.join(DATA_DIR, file)
            try:
                pdf_doc = fitz.open(pdf_path)
                for page_num in range(len(pdf_doc)):
                    page = pdf_doc[page_num]
                    raw_text = page.get_text()
                    cleaned_text = clean_text(raw_text)
                    
                    if cleaned_text:
                        documents.append(Document(
                            page_content=cleaned_text,
                            metadata={"source": file, "page": page_num + 1, "file_type": "pdf"}
                        ))
                pdf_doc.close()
                processed_files.add(file)
            except Exception as e:
                st.error(f"Error processing PDF {file}: {e}")
    
    # Process CSV files
    for file in os.listdir(DATA_DIR):
        if file.endswith(".csv"):
            csv_path = os.path.join(DATA_DIR, file)
            csv_docs = load_csv_file(csv_path, file)
            documents.extend(csv_docs)
            processed_files.add(file)
    
    if len(documents) == 0:
        return None, None, None, None, "No PDF or CSV files found in data directory."
    
    # Chunking
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)
    chunks = deduplicate_chunks(chunks, verbose=False)
    
    # Embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    # Vector Store
    if not rebuild_index and os.path.exists(CHROMA_DB_PATH) and os.listdir(CHROMA_DB_PATH):
        vectorstore = Chroma(
            persist_directory=CHROMA_DB_PATH,
            embedding_function=embeddings
        )
    else:
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=CHROMA_DB_PATH
        )
    
    # Retriever
    class DeduplicatingRetriever:
        def __init__(self, vectorstore, k: int = MAX_RETRIEVAL_CHUNKS):
            self.vectorstore = vectorstore
            self.k = k
        
        def get_relevant_documents(self, query: str) -> List[Document]:
            retrieved = self.vectorstore.similarity_search(query, k=self.k * 2)
            unique_docs = deduplicate_chunks(retrieved, verbose=False)
            return unique_docs[:self.k]
    
    retriever = DeduplicatingRetriever(vectorstore, k=MAX_RETRIEVAL_CHUNKS)
    
    # LLM
    llm = Ollama(
        model="llama3.2:3b",
        temperature=0.1,
        num_predict=512
    )
    
    # RAG Chain
    template = """You are a highly precise and professional assistant. Your task is to provide clear, accurate, and well-structured answers based **ONLY** on the provided context.  

Guidelines:  
1. Base your answer strictly on the context; do not make assumptions or add external information.  
2. Provide a detailed, logically organized answer when the context contains relevant information.  
3. If the context does not explicitly contain the answer, respond exactly with:
"Not specified in the provided documents."  
4. Use clear formatting (bullet points, numbered lists, or paragraphs) to improve readability.  
5. Keep your language concise but professional.  

Context from documents:  
{context}

Question: {question}

Provide a precise, comprehensive, and structured answer based on the context above:"""

    prompt = PromptTemplate.from_template(template)
    
    def format_docs(docs: List[Document]) -> str:
        formatted = []
        total_length = 0
        seen_hashes: Set[str] = set()
        
        for doc in docs:
            chunk_hash = get_chunk_hash(doc)
            if chunk_hash in seen_hashes:
                continue
            seen_hashes.add(chunk_hash)
            
            source = doc.metadata.get('source', 'Unknown')
            file_type = doc.metadata.get('file_type', 'unknown')
            
            if file_type == "csv":
                row = doc.metadata.get('row', '?')
                citation = f"[Source: {source} | Row {row}]"
            else:
                page = doc.metadata.get('page', '?')
                citation = f"[Source: {source} | Page {page}]"
            
            chunk_text = f"{citation}\n{doc.page_content}"
            chunk_tokens = len(chunk_text) // 4
            
            if total_length + chunk_tokens > MAX_CONTEXT_TOKENS:
                break
            
            formatted.append(chunk_text)
            total_length += chunk_tokens
        
        if not formatted:
            return "No relevant context found."
        
        return "\n\n---\n\n".join(formatted)
    
    def retrieve_and_format(query: str) -> str:
        docs = retriever.get_relevant_documents(query)
        return format_docs(docs)
    
    rag_chain = (
        {
            "context": RunnableLambda(lambda query: retrieve_and_format(query)),
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    
    source_counts = Counter([chunk.metadata.get('source', 'Unknown') for chunk in chunks])
    
    return rag_chain, retriever, vectorstore, source_counts, None

# Main UI
def main():
    # Header
    st.markdown('<h1 class="main-header">📚 RAG Document Assistant</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Ask questions about your PDF and CSV documents</p>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Settings")
        rebuild_index = st.checkbox("Rebuild Index", value=False, help="Rebuild the vector database from scratch")
        
        if st.button("🔄 Refresh System"):
            st.cache_resource.clear()
            st.rerun()
        
        st.markdown("---")
        st.header("📊 System Info")
        
        # Initialize system
        with st.spinner("Initializing RAG system..."):
            rag_chain, retriever, vectorstore, source_counts, error = initialize_rag_system(rebuild_index)
        
        if error:
            st.error(error)
            st.stop()
        
        if source_counts:
            st.subheader("📁 Loaded Documents")
            for source, count in source_counts.items():
                st.write(f"📄 **{source}**: {count} chunks")
    
    # Main content area
    col1, col2 = st.columns([3, 1])
    
    with col1:
        # Query input
        query = st.text_input(
            "💬 Ask a question:",
            placeholder="e.g., What is the architecture of Hiroshi?",
            key="query_input"
        )
    
    with col2:
        st.write("")  # Spacing
        submit_button = st.button("🔍 Search", type="primary", use_container_width=True)
    
    # Process query
    if submit_button and query:
        if not rag_chain:
            st.error("RAG system not initialized. Please check the sidebar.")
            st.stop()
        
        # Create columns for results
        col_result, col_sources = st.columns([2, 1])
        
        # Retrieve documents once
        with st.spinner("🔍 Searching documents and generating answer..."):
            try:
                # Retrieve documents
                retrieved_docs = retriever.get_relevant_documents(query)
                
                with col_result:
                    st.markdown("### 💡 Answer")
                    
                    # Generate answer
                    start_time = time.time()
                    answer = rag_chain.invoke(query)
                    elapsed_time = time.time() - start_time
                    
                    # Display answer with beautiful formatting
                    st.markdown("""
                    <div class="answer-container">
                    """, unsafe_allow_html=True)
                    # Use st.markdown for proper markdown rendering
                    st.markdown(answer)
                    st.markdown("""
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Show performance metrics
                    st.caption(f"⏱️ Generated in {elapsed_time:.2f}s | 📊 Used {len(retrieved_docs)} unique chunks")
                
                with col_sources:
                    st.markdown("### 📚 Sources")
                    seen_previews = set()
                    
                    for i, doc in enumerate(retrieved_docs, 1):
                        source = doc.metadata.get('source', 'Unknown')
                        file_type = doc.metadata.get('file_type', 'unknown')
                        
                        if file_type == "csv":
                            row = doc.metadata.get('row', '?')
                            location = f"Row {row}"
                        else:
                            page = doc.metadata.get('page', '?')
                            location = f"Page {page}"
                        
                        preview = doc.page_content[:150].replace('\n', ' ')
                        preview_key = f"{source}_{location}_{preview[:50]}"
                        
                        if preview_key not in seen_previews:
                            seen_previews.add(preview_key)
                            with st.expander(f"📄 {source} - {location}", expanded=False):
                                st.markdown(f"**Source:** {source}  \n**Location:** {location}")
                                st.markdown(f"**Preview:**  \n{preview}...")
                    
            except Exception as e:
                st.error(f"❌ Error: {e}")
                st.info("💡 Make sure Ollama is running: `ollama serve`")
    
    # Show example queries if no query entered
    elif not query:
        st.markdown("---")
        st.markdown("### 💡 Example Questions")
        example_queries = [
            "What is the architecture of Hiroshi?",
            "Which currencies does Bridge support?",
            "Explain the transaction processing flow",
            "What are the security features?"
        ]
        
        cols = st.columns(2)
        for idx, example in enumerate(example_queries):
            with cols[idx % 2]:
                if st.button(f"💬 {example}", key=f"example_{idx}", use_container_width=True):
                    st.session_state.query_input = example
                    st.rerun()

if __name__ == "__main__":
    main()

