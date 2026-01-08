# PDF RAG System

A minimal local RAG pipeline using Ollama + Llama 3 with beautiful ChatGPT-style Streamlit UI.

## 🚀 Quick Start (New Setup)

**For complete step-by-step instructions, see [SETUP_GUIDE.md](SETUP_GUIDE.md)**

### Quick Setup Steps:
1. **Clone/Copy** the repository to your laptop
2. **Install dependencies**: `pip install -r requirements.txt`
3. **Install Ollama**: Download from https://ollama.ai
4. **Pull model**: `ollama pull llama3.2:3b`
5. **Start Ollama**: `ollama serve` (keep this running)
6. **Run app**: `python -m streamlit run streamlit_app.py`

## Features

- ✅ **ChatGPT-Style UI**: Modern chat interface with conversation history
- ✅ **File Upload**: Upload PDF/CSV files directly through the web interface
- ✅ **Document Selection**: Choose which documents to search
- ✅ **Deduplication**: Prevents duplicate chunks from being retrieved
- ✅ **Multi-format Support**: Handles both PDF and CSV files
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

Run the ChatGPT-style web interface:
```bash
# Make sure Ollama is running first!
ollama serve

# Then in another terminal:
python -m streamlit run streamlit_app.py
```

Features:
- 💬 ChatGPT-style chat interface with scrollable history
- 📤 Upload documents directly through the UI
- 📋 Select which documents to search
- ⏳ Loading spinner during queries
- 📊 Source citations with expandable previews
- ⚡ Performance metrics
- 🔄 Automatic index rebuilding when new files are added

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

