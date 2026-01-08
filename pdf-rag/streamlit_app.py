import streamlit as st
import sys
import os
import shutil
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

# Page configuration - ChatGPT style
st.set_page_config(
    page_title="RAG Document Assistant",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ChatGPT-style CSS
st.markdown("""
    <style>
    /* Main container */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }
    
    /* Chat messages */
    .chat-message {
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
        display: flex;
        align-items: flex-start;
    }
    
    .user-message {
        background-color: #f0f2f6;
        margin-left: 20%;
    }
    
    .assistant-message {
        background-color: #ffffff;
        border: 1px solid #e5e7eb;
        margin-right: 20%;
    }
    
    /* Input area - fixed at bottom */
    .stTextInput>div>div>input {
        border-radius: 25px;
        padding: 0.75rem 1.5rem;
        font-size: 1rem;
    }
    
    /* Button styling */
    .stButton>button {
        border-radius: 25px;
        padding: 0.5rem 1.5rem;
        font-weight: 500;
    }
    
    /* Sidebar */
    .css-1d391kg {
        padding-top: 2rem;
    }
    
    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    
    /* Scrollable chat container */
    .chat-container {
        height: calc(100vh - 200px);
        overflow-y: auto;
        padding: 1rem;
    }
    
    /* File upload area */
    .uploaded-file {
        padding: 0.5rem;
        margin: 0.5rem 0;
        background: #f0f2f6;
        border-radius: 0.5rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    
    /* Document selection checkbox */
    .document-item {
        padding: 0.75rem;
        margin: 0.5rem 0;
        background: #f9fafb;
        border-radius: 0.5rem;
        border: 2px solid #e5e7eb;
        transition: all 0.2s;
    }
    
    .document-item:hover {
        border-color: #667eea;
        background: #f3f4f6;
    }
    
    .document-item.selected {
        border-color: #667eea;
        background: #eef2ff;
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

# Initialize session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "selected_documents" not in st.session_state:
    st.session_state.selected_documents = set()

if "uploaded_files" not in st.session_state:
    st.session_state.uploaded_files = []

if "needs_rebuild" not in st.session_state:
    st.session_state.needs_rebuild = False

# Initialize spaCy
@st.cache_resource
def init_spacy():
    try:
        nlp = spacy.load("en_core_web_sm")
        return nlp, True
    except OSError:
        return None, False

nlp, spacy_available = init_spacy()

# Helper functions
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

def process_uploaded_file(uploaded_file) -> bool:
    """Process and save uploaded file."""
    try:
        # Ensure data directory exists
        os.makedirs(DATA_DIR, exist_ok=True)
        
        # Save file
        file_path = os.path.join(DATA_DIR, uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        return True
    except Exception as e:
        st.error(f"Error saving file: {e}")
        return False

def get_available_documents():
    """Get list of available documents in data directory."""
    if not os.path.exists(DATA_DIR):
        return []
    
    documents = []
    for file in os.listdir(DATA_DIR):
        if file.endswith((".pdf", ".csv")):
            file_path = os.path.join(DATA_DIR, file)
            file_size = os.path.getsize(file_path) / (1024 * 1024)  # MB
            file_type = "PDF" if file.endswith(".pdf") else "CSV"
            documents.append({
                "name": file,
                "type": file_type,
                "size": f"{file_size:.2f} MB"
            })
    return documents

# Initialize RAG system
@st.cache_resource
def initialize_rag_system(rebuild_index: bool = False):
    """Initialize the RAG system with documents and vector store."""
    
    # Load documents
    documents = []
    processed_files = set()
    
    if not os.path.exists(DATA_DIR):
        os.makedirs(DATA_DIR, exist_ok=True)
        return None, None, None, None, "No data directory found."
    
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
    
    # Retriever with document filtering
    class DeduplicatingRetriever:
        def __init__(self, vectorstore, k: int = MAX_RETRIEVAL_CHUNKS, selected_sources: Optional[Set[str]] = None):
            self.vectorstore = vectorstore
            self.k = k
            self.selected_sources = selected_sources
        
        def get_relevant_documents(self, query: str) -> List[Document]:
            # Retrieve more chunks initially
            retrieved = self.vectorstore.similarity_search(query, k=self.k * 3)
            
            # Filter by selected documents if any are selected
            if self.selected_sources and len(self.selected_sources) > 0:
                retrieved = [doc for doc in retrieved if doc.metadata.get('source') in self.selected_sources]
            
            # Deduplicate
            unique_docs = deduplicate_chunks(retrieved, verbose=False)
            
            # Limit to k chunks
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
    
    def retrieve_and_format(query: str, selected_sources: Optional[Set[str]] = None) -> str:
        # Create retriever with selected sources
        temp_retriever = DeduplicatingRetriever(vectorstore, k=MAX_RETRIEVAL_CHUNKS, selected_sources=selected_sources)
        docs = temp_retriever.get_relevant_documents(query)
        return format_docs(docs)
    
    source_counts = Counter([chunk.metadata.get('source', 'Unknown') for chunk in chunks])
    
    return vectorstore, llm, prompt, source_counts, None

# Main UI
def main():
    # Sidebar - Document Management
    with st.sidebar:
        st.title("📚 Document Manager")
        
        # File Upload Section
        st.subheader("📤 Upload Documents")
        uploaded_files = st.file_uploader(
            "Upload PDF or CSV files",
            type=["pdf", "csv"],
            accept_multiple_files=True,
            help="Upload PDF or CSV files to add to your knowledge base"
        )
        
        if uploaded_files:
            for uploaded_file in uploaded_files:
                if process_uploaded_file(uploaded_file):
                    st.success(f"✅ {uploaded_file.name} uploaded successfully!")
                    st.session_state.needs_rebuild = True
                    st.cache_resource.clear()
        
        st.markdown("---")
        
        # Document Selection Section
        st.subheader("📋 Select Documents")
        st.caption("Choose which documents to search (leave empty to search all)")
        
        available_docs = get_available_documents()
        
        if not available_docs:
            st.info("No documents found. Upload files to get started.")
        else:
            # Select all / Deselect all buttons
            col1, col2 = st.columns(2)
            with col1:
                if st.button("Select All", use_container_width=True):
                    st.session_state.selected_documents = {doc["name"] for doc in available_docs}
                    st.rerun()
            with col2:
                if st.button("Clear All", use_container_width=True):
                    st.session_state.selected_documents = set()
                    st.rerun()
            
            # Document checkboxes
            for doc in available_docs:
                is_selected = doc["name"] in st.session_state.selected_documents
                checkbox = st.checkbox(
                    f"📄 {doc['name']} ({doc['type']})",
                    value=is_selected,
                    key=f"doc_{doc['name']}"
                )
                
                if checkbox and doc["name"] not in st.session_state.selected_documents:
                    st.session_state.selected_documents.add(doc["name"])
                elif not checkbox and doc["name"] in st.session_state.selected_documents:
                    st.session_state.selected_documents.remove(doc["name"])
            
            # Show selection count
            if st.session_state.selected_documents:
                st.info(f"🔍 Searching in {len(st.session_state.selected_documents)} selected document(s)")
            else:
                st.info("🔍 Searching in all documents")
        
        st.markdown("---")
        
        # System Status
        st.subheader("⚙️ System Status")
        
        # Initialize system
        with st.spinner("Loading RAG system..."):
            vectorstore, llm, prompt, source_counts, error = initialize_rag_system(
                rebuild_index=st.session_state.needs_rebuild
            )
        
        if error:
            st.error(error)
        elif source_counts:
            st.success("✅ System Ready")
            st.caption(f"📊 {sum(source_counts.values())} chunks from {len(source_counts)} files")
        
        # Clear chat button
        st.markdown("---")
        if st.button("🗑️ Clear Chat History", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()
    
    # Main Chat Interface
    st.title("💬 RAG Document Assistant")
    st.caption("Ask questions about your documents. Select specific documents in the sidebar to narrow your search.")
    
    # Chat History Display
    chat_container = st.container()
    
    with chat_container:
        # Display chat history
        for i, message in enumerate(st.session_state.chat_history):
            if message["role"] == "user":
                with st.chat_message("user"):
                    st.write(message["content"])
            else:
                with st.chat_message("assistant"):
                    st.markdown(message["content"])
                    if "sources" in message:
                        with st.expander("📚 Sources", expanded=False):
                            for source in message["sources"]:
                                st.caption(f"📄 {source}")
    
    # Input area at bottom
    query = st.chat_input("Ask a question about your documents...")
    
    if query:
        # Add user message to history
        st.session_state.chat_history.append({
            "role": "user",
            "content": query
        })
        
        # Display user message
        with st.chat_message("user"):
            st.write(query)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("🔍 Searching documents and generating answer..."):
                try:
                    if not vectorstore or not llm or not prompt:
                        st.error("System not initialized. Please check the sidebar.")
                    else:
                        # Create retriever with selected documents
                        selected_sources = st.session_state.selected_documents if st.session_state.selected_documents else None
                        
                        class DeduplicatingRetriever:
                            def __init__(self, vectorstore, k: int = MAX_RETRIEVAL_CHUNKS, selected_sources: Optional[Set[str]] = None):
                                self.vectorstore = vectorstore
                                self.k = k
                                self.selected_sources = selected_sources
                            
                            def get_relevant_documents(self, query: str) -> List[Document]:
                                retrieved = self.vectorstore.similarity_search(query, k=self.k * 3)
                                if self.selected_sources and len(self.selected_sources) > 0:
                                    retrieved = [doc for doc in retrieved if doc.metadata.get('source') in self.selected_sources]
                                unique_docs = deduplicate_chunks(retrieved, verbose=False)
                                return unique_docs[:self.k]
                        
                        retriever = DeduplicatingRetriever(vectorstore, k=MAX_RETRIEVAL_CHUNKS, selected_sources=selected_sources)
                        
                        # Retrieve documents
                        retrieved_docs = retriever.get_relevant_documents(query)
                        
                        # Format documents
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
                        
                        context = format_docs(retrieved_docs)
                        
                        # Generate answer
                        start_time = time.time()
                        formatted_prompt = prompt.format(context=context, question=query)
                        answer = llm.invoke(formatted_prompt)
                        elapsed_time = time.time() - start_time
                        
                        # Display answer
                        st.markdown(answer)
                        
                        # Get unique sources
                        sources = list(set([doc.metadata.get('source', 'Unknown') for doc in retrieved_docs]))
                        
                        # Show sources
                        with st.expander("📚 Sources", expanded=False):
                            for source in sources:
                                st.caption(f"📄 {source}")
                        
                        st.caption(f"⏱️ Generated in {elapsed_time:.2f}s | 📊 Used {len(retrieved_docs)} chunks")
                        
                        # Add assistant message to history
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": answer,
                            "sources": sources
                        })
                        
                except Exception as e:
                    error_msg = f"❌ Error: {e}"
                    st.error(error_msg)
                    st.info("💡 Make sure Ollama is running: `ollama serve`")
                    
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": error_msg
                    })

if __name__ == "__main__":
    main()
