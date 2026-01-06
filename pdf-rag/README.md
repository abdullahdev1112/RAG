# PDF RAG System

A minimal local RAG pipeline using Ollama + Llama 3.

## Setup

1. Install packages:
```bash
pip install langchain langchain-community pypdf sentence-transformers faiss-cpu ollama
```

2. Verify Ollama has llama3:
```bash
ollama list
```

3. Add your PDFs to the `data/` folder

4. Run:
```bash
python app.py
```

## Usage

- Ask questions about your PDFs
- Type 'exit' to quit

