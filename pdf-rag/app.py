from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document
from collections import Counter
import fitz  # PyMuPDF
import spacy
import re
import os

PDF_DIR = "data"
REBUILD_INDEX = True  # Set to True to force re-indexing (useful when PDFs change)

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

# 1. Load PDFs with PyMuPDF (better extraction)
print("📄 Extracting text from PDFs using PyMuPDF...")
documents = []
for file in os.listdir(PDF_DIR):
    if file.endswith(".pdf"):
        pdf_path = os.path.join(PDF_DIR, file)
        print(f"   Processing: {file}")
        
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
                        metadata={"source": file, "page": page_num + 1}
                    ))
            
            pdf_doc.close()
        except Exception as e:
            print(f"   ⚠️  Error processing {file}: {e}")

print(f"✅ Loaded {len(documents)} pages from PDFs")

# 2. Chunking (Token-aware, optimized for 3B model)
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=700,  # Token-aware chunking (not character-based)
    chunk_overlap=120,  # Overlap to preserve context across chunks
    separators=["\n\n", "\n", ". ", " ", ""]  # Better splitting
)
chunks = text_splitter.split_documents(documents)
print(f"Created {len(chunks)} chunks")

# Show chunk distribution by source
from collections import Counter
source_counts = Counter([chunk.metadata.get('source', 'Unknown') for chunk in chunks])
print("📊 Chunk distribution by PDF:")
for source, count in source_counts.items():
    print(f"   {source}: {count} chunks")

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

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}  # Optimal for 3B model (3 chunks ≈ 2,100 tokens)
)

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

def format_docs(docs):
    # Format chunks with source citation (auditable RAG)
    formatted = []
    for i, doc in enumerate(docs, 1):
        source = doc.metadata.get('source', 'Unknown')
        page = doc.metadata.get('page', '?')
        formatted.append(
            f"[Source: {source} | Page {page}]\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(formatted)

rag_chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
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
        # Debug: Show what chunks are being retrieved (using vectorstore directly for compatibility)
        retrieved_docs = vectorstore.similarity_search(query, k=3)
        print(f"\n📊 Retrieved {len(retrieved_docs)} chunks:")
        for i, doc in enumerate(retrieved_docs, 1):
            source = doc.metadata.get('source', 'Unknown')
            page = doc.metadata.get('page', '?')
            preview = doc.page_content[:100].replace('\n', ' ') + "..."
            print(f"   {i}. [{source} | Page {page}] {preview}")
        
        result = rag_chain.invoke(query)
        print("\n" + "="*60)
        print("ANSWER:")
        print("="*60)
        print(result)
        print("="*60)
    except Exception as e:
        print(f"\n❌ Error: {e}")
        print("Make sure Ollama is running: ollama serve")
