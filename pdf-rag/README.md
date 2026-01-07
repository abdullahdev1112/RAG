# PDF RAG System

A minimal local RAG pipeline using Ollama + Llama 3 with beautiful Streamlit UI.

## Features

- ✅ **Deduplication**: Prevents duplicate chunks from being retrieved
- ✅ **Multi-format Support**: Handles both PDF and CSV files
- ✅ **Beautiful UI**: Modern Streamlit interface with loading spinners
- ✅ **Fast & Accurate**: Optimized for 3B model with token management
- ✅ **Source Citations**: Shows which document and page/row each answer comes from

## Setup

1. Install packages:
```bash
pip install -r requirements.txt
```

2. Install spaCy model (optional but recommended):
```bash
python -m spacy download en_core_web_sm
```

3. Verify Ollama has llama3.2:3b:
```bash
ollama list
# If not installed:
ollama pull llama3.2:3b
```

4. Start Ollama server:
```bash
ollama serve
```

5. Add your PDFs and/or CSV files to the `data/` folder

## Usage

### Streamlit UI (Recommended) 🎨

Run the beautiful web interface:
```bash
streamlit run streamlit_app.py
```

Features:
- 🎨 Beautiful gradient UI
- ⏳ Loading spinner on query button
- 📊 Source citations with expandable previews
- ⚡ Performance metrics
- 🔄 Easy index rebuilding

### Command Line Interface

Run the CLI version:
```bash
python app.py
```

- Ask questions about your documents
- Type 'exit' to quit

## Configuration

Edit `app.py` or `streamlit_app.py` to adjust:
- `REBUILD_INDEX`: Set to `True` to rebuild the vector database
- `MAX_RETRIEVAL_CHUNKS`: Number of chunks to retrieve (default: 5)
- `CHUNK_SIZE`: Token size for chunks (default: 700)
- `MAX_CONTEXT_TOKENS`: Maximum tokens for context (default: 3000)

