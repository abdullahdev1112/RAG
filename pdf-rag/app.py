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
import os
import csv
import hashlib
from typing import List, Set

DATA_DIR = "data"
REBUILD_INDEX = True  # Set to True to force re-indexing (useful when files change)
MAX_CONTEXT_TOKENS = 3000  # Maximum tokens for context (3B model limit consideration)
CHUNK_SIZE = 700  # Token-aware chunking
CHUNK_OVERLAP = 120  # Overlap to preserve context
MAX_RETRIEVAL_CHUNKS = 5  # Retrieve more initially, then deduplicate

# Initialize spaCy (with fallback if model not installed)
try:
    nlp = spacy.load("en_core_web_sm")
    spacy_available = True
    print("✅ spaCy model loaded")
except OSError:
    print("⚠️  spaCy model not found. Install with: python -m spacy download en_core_web_sm")
    print("   Continuing with regex-only cleaning...")
    nlp = None
    spacy_available = False

def clean_text(text: str) -> str:
    """
    Minimal, legally-safe text cleaning.
    Preserves exact wording, only fixes formatting issues.
    """
    # Normalize whitespace (multiple spaces to single space)
    text = re.sub(r'\s+', ' ', text)
    
    # Fix hyphen breaks (word- \n word -> word-word)
    text = re.sub(r'-\s+', '', text)
    
    # Remove page numbers (Page X, - X -, etc.)
    text = re.sub(r'Page\s+\d+', '', text, flags=re.IGNORECASE)
    text = re.sub(r'-\s*\d+\s*-', '', text)
    
    # Fix multiple newlines
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    # Use spaCy for sentence boundary correction if available
    if spacy_available and nlp:
        try:
            doc = nlp(text)
            sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
            text = " ".join(sentences)
        except:
            pass  # Fallback to regex if spaCy fails
    
    return text.strip()

def load_csv_file(csv_path: str, file_name: str) -> List[Document]:
    """Load and process CSV file into Document objects."""
    documents = []
    try:
        with open(csv_path, 'r', encoding='utf-8', errors='ignore') as f:
            # Try to detect delimiter
            sample = f.read(1024)
            f.seek(0)
            sniffer = csv.Sniffer()
            delimiter = sniffer.sniff(sample).delimiter
            
            reader = csv.DictReader(f, delimiter=delimiter)
            rows = list(reader)
            
            if not rows:
                return documents
            
            # Convert each row to text format
            for idx, row in enumerate(rows, 1):
                # Create a readable text representation
                row_text = "\n".join([f"{key}: {value}" for key, value in row.items() if value])
                if row_text.strip():
                    documents.append(Document(
                        page_content=row_text,
                        metadata={"source": file_name, "row": idx, "file_type": "csv"}
                    ))
            
            # Also create a combined document for better context
            if len(rows) > 0:
                headers = list(rows[0].keys())
                combined_text = f"CSV Data from {file_name}\n\n"
                combined_text += "Columns: " + ", ".join(headers) + "\n\n"
                combined_text += "Sample rows:\n"
                for idx, row in enumerate(rows[:10], 1):  # First 10 rows as sample
                    row_text = " | ".join([f"{key}: {value}" for key, value in row.items() if value])
                    combined_text += f"Row {idx}: {row_text}\n"
                
                documents.append(Document(
                    page_content=combined_text,
                    metadata={"source": file_name, "file_type": "csv", "summary": True}
                ))
    except Exception as e:
        print(f"   ⚠️  Error processing CSV {file_name}: {e}")
    
    return documents

def get_chunk_hash(doc: Document) -> str:
    """Generate a hash for a document chunk to detect duplicates."""
    # Normalize content for hashing (remove extra whitespace)
    normalized_content = re.sub(r'\s+', ' ', doc.page_content.strip().lower())
    # Include metadata in hash to distinguish same content from different sources
    metadata_str = f"{doc.metadata.get('source', '')}_{doc.metadata.get('page', '')}_{doc.metadata.get('row', '')}"
    hash_input = f"{normalized_content}_{metadata_str}"
    return hashlib.md5(hash_input.encode()).hexdigest()

def deduplicate_chunks(chunks: List[Document], verbose: bool = False) -> List[Document]:
    """Remove duplicate chunks based on content hash.
    
    Args:
        chunks: List of documents to deduplicate
        verbose: If True, print warnings for duplicates. Default False for silent operation.
    """
    seen_hashes: Set[str] = set()
    unique_chunks = []
    duplicate_count = 0
    
    for chunk in chunks:
        chunk_hash = get_chunk_hash(chunk)
        if chunk_hash not in seen_hashes:
            seen_hashes.add(chunk_hash)
            unique_chunks.append(chunk)
        else:
            duplicate_count += 1
            # Only log if verbose mode is enabled
            if verbose:
                source = chunk.metadata.get('source', 'Unknown')
                print(f"   ⚠️  Skipping duplicate chunk from {source}")
    
    # Show summary only during indexing (verbose mode)
    if verbose and duplicate_count > 0:
        print(f"   ℹ️  Removed {duplicate_count} duplicate chunk(s)")
    
    return unique_chunks

# 1. Load PDFs and CSV files
print("📄 Extracting text from PDFs and CSV files...")
documents = []
processed_files = set()

# Check if data directory exists
if not os.path.exists(DATA_DIR):
    print(f"❌ Error: Data directory '{DATA_DIR}' does not exist. Creating it...")
    os.makedirs(DATA_DIR, exist_ok=True)
    print(f"✅ Created '{DATA_DIR}' directory. Please add PDF or CSV files to it.")
    exit(1)

# Process PDF files
for file in os.listdir(DATA_DIR):
    if file.endswith(".pdf"):
        pdf_path = os.path.join(DATA_DIR, file)
        print(f"   Processing PDF: {file}")
        
        try:
            pdf_doc = fitz.open(pdf_path)
            for page_num in range(len(pdf_doc)):
                page = pdf_doc[page_num]
                raw_text = page.get_text()
                
                # Clean the text (minimal, safe cleaning)
                cleaned_text = clean_text(raw_text)
                
                if cleaned_text:  # Only add non-empty pages
                    documents.append(Document(
                        page_content=cleaned_text,
                        metadata={"source": file, "page": page_num + 1, "file_type": "pdf"}
                    ))
            
            pdf_doc.close()
            processed_files.add(file)
        except Exception as e:
            print(f"   ⚠️  Error processing PDF {file}: {e}")

# Process CSV files
for file in os.listdir(DATA_DIR):
    if file.endswith(".csv"):
        csv_path = os.path.join(DATA_DIR, file)
        print(f"   Processing CSV: {file}")
        csv_docs = load_csv_file(csv_path, file)
        documents.extend(csv_docs)
        processed_files.add(file)

if len(documents) == 0:
    print(f"⚠️  No PDF or CSV files found in '{DATA_DIR}' directory.")
    print("   Please add PDF (.pdf) or CSV (.csv) files to the data directory.")
    exit(1)

print(f"✅ Loaded {len(documents)} documents from {len(processed_files)} files")

# 2. Chunking (Token-aware, optimized for 3B model)
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,  # Token-aware chunking (not character-based)
    chunk_overlap=CHUNK_OVERLAP,  # Overlap to preserve context across chunks
    separators=["\n\n", "\n", ". ", " ", ""]  # Better splitting
)
chunks = text_splitter.split_documents(documents)
print(f"Created {len(chunks)} chunks before deduplication")

# Remove duplicate chunks at ingestion level (verbose=True to show progress)
chunks = deduplicate_chunks(chunks, verbose=True)
print(f"✅ {len(chunks)} unique chunks after deduplication")

# Show chunk distribution by source
source_counts = Counter([chunk.metadata.get('source', 'Unknown') for chunk in chunks])
print("📊 Chunk distribution by file:")
for source, count in source_counts.items():
    file_type = next((chunk.metadata.get('file_type', 'unknown') for chunk in chunks if chunk.metadata.get('source') == source), 'unknown')
    print(f"   {source} ({file_type}): {count} chunks")

# 3. Embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# 4. Vector Store - ChromaDB (Persistent storage, faster on subsequent runs)
CHROMA_DB_PATH = "chroma_db"

# Check if database exists and rebuild flag
if not REBUILD_INDEX and os.path.exists(CHROMA_DB_PATH) and os.listdir(CHROMA_DB_PATH):
    print(f"📂 Loading existing ChromaDB from {CHROMA_DB_PATH}...")
    vectorstore = Chroma(
        persist_directory=CHROMA_DB_PATH,
        embedding_function=embeddings
    )
    print("✅ Loaded existing vector database")
else:
    if REBUILD_INDEX:
        print(f"🔄 Rebuilding ChromaDB (REBUILD_INDEX=True)...")
    else:
        print(f"📦 Creating new ChromaDB at {CHROMA_DB_PATH}...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DB_PATH
    )
    print("✅ Vector database created and saved")

# Custom retriever with deduplication
class DeduplicatingRetriever:
    """Custom retriever that ensures no duplicate chunks are returned."""
    
    def __init__(self, vectorstore, k: int = MAX_RETRIEVAL_CHUNKS):
        self.vectorstore = vectorstore
        self.k = k
    
    def get_relevant_documents(self, query: str) -> List[Document]:
        """Retrieve documents and deduplicate them."""
        # Retrieve more chunks initially to account for duplicates
        retrieved = self.vectorstore.similarity_search(query, k=self.k * 2)
        
        # Deduplicate silently (verbose=False)
        unique_docs = deduplicate_chunks(retrieved, verbose=False)
        
        # Limit to k chunks, prioritizing by order (most similar first)
        return unique_docs[:self.k]
    
    def __call__(self, query: str) -> List[Document]:
        return self.get_relevant_documents(query)

# Create base retriever
base_retriever = vectorstore.as_retriever(
    search_kwargs={"k": MAX_RETRIEVAL_CHUNKS * 2}  # Get more initially for deduplication
)

# Wrap with deduplicating retriever
deduplicating_retriever = DeduplicatingRetriever(vectorstore, k=MAX_RETRIEVAL_CHUNKS)

# 5. LLM (Ollama) - Using 3B model for faster responses
llm = Ollama(
    model="llama3.2:3b",  # 3 billion parameters - faster and lighter
    temperature=0.1,  # Lower temperature for more precise, focused answers
    num_predict=512  # Limit response length for faster generation
)

# 6. RAG Chain using LCEL (Optimized prompt with hallucination guard)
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
    """Format chunks with source citation, ensuring no duplicates and token limit."""
    formatted = []
    total_length = 0
    seen_hashes: Set[str] = set()
    
    for doc in docs:
        # Check for duplicates again (safety check)
        chunk_hash = get_chunk_hash(doc)
        if chunk_hash in seen_hashes:
            continue
        seen_hashes.add(chunk_hash)
        
        source = doc.metadata.get('source', 'Unknown')
        file_type = doc.metadata.get('file_type', 'unknown')
        
        # Format based on file type
        if file_type == "csv":
            row = doc.metadata.get('row', '?')
            citation = f"[Source: {source} | Row {row}]"
        else:
            page = doc.metadata.get('page', '?')
            citation = f"[Source: {source} | Page {page}]"
        
        chunk_text = f"{citation}\n{doc.page_content}"
        
        # Rough token estimation (1 token ≈ 4 characters)
        chunk_tokens = len(chunk_text) // 4
        
        # Check if adding this chunk would exceed token limit
        if total_length + chunk_tokens > MAX_CONTEXT_TOKENS:
            break
        
        formatted.append(chunk_text)
        total_length += chunk_tokens
    
    if not formatted:
        return "No relevant context found."
    
    return "\n\n---\n\n".join(formatted)

def retrieve_and_format(query: str) -> str:
    """Retrieve documents with deduplication and format them."""
    docs = deduplicating_retriever.get_relevant_documents(query)
    return format_docs(docs)

# Create a runnable lambda for context retrieval
# When invoked with a string, both context and question receive the same string
rag_chain = (
    {
        "context": RunnableLambda(lambda query: retrieve_and_format(query)),
        "question": RunnablePassthrough()
    }
    | prompt
    | llm
    | StrOutputParser()
)

# 7. Ask loop
while True:
    query = input("\nAsk a question (or type 'exit'): ")
    if query.lower() == "exit":
        break

    print("\n🔍 Searching documents and generating answer...")
    try:
        # Retrieve with deduplication
        retrieved_docs = deduplicating_retriever.get_relevant_documents(query)
        
        # Show retrieved chunks (after deduplication)
        print(f"\n📊 Retrieved {len(retrieved_docs)} unique chunks:")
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
            
            preview = doc.page_content[:100].replace('\n', ' ') + "..."
            preview_key = f"{source}_{location}_{preview[:50]}"
            
            # Avoid showing duplicate previews
            if preview_key not in seen_previews:
                seen_previews.add(preview_key)
                print(f"   {i}. [{source} | {location}] {preview}")
        
        # Generate answer
        result = rag_chain.invoke(query)
        print("\n" + "="*60)
        print("ANSWER:")
        print("="*60)
        print(result)
        print("="*60)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
        print("Make sure Ollama is running: ollama serve")
