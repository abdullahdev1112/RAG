# 🚀 Complete Setup Guide - RAG Document Assistant

This guide will help you set up and run the RAG Document Assistant on your laptop from scratch.

## Prerequisites

- Python 3.8 or higher installed
- Git installed (for cloning)
- Internet connection (for downloading models and packages)

---

## Step 1: Clone the Repository

Open your terminal/command prompt and navigate to where you want to clone the project:

```bash
# Clone the repository
git clone <your-repository-url>
cd RAG/pdf-rag
```

Or if you're copying the files manually, just navigate to the `pdf-rag` folder.

---

## Step 2: Install Python Dependencies

Simply install all required packages using pip:

```bash
# Install all required packages
pip install -r requirements.txt
```

This will install:
- Streamlit (for the web UI)
- LangChain (for RAG functionality)
- ChromaDB (for vector storage)
- PyMuPDF (for PDF processing)
- Sentence Transformers (for embeddings)
- And other dependencies

**Note:** This may take a few minutes as it downloads large packages.

---

## Step 4: Install spaCy Model (Optional but Recommended)

For better text processing:

```bash
python -m spacy download en_core_web_sm
```

---

## Step 5: Install and Setup Ollama

Ollama is required to run the LLM locally.

### Download Ollama:
1. Go to: https://ollama.ai/download
2. Download the installer for your operating system
3. Install it following the installer instructions

### Pull the Required Model:
After installing Ollama, open a new terminal and run:

```bash
ollama pull llama3.2:3b
```

This downloads the 3 billion parameter model (about 2GB).

### Start Ollama Server:
```bash
ollama serve
```

**Important:** Keep this terminal window open! Ollama needs to be running for the app to work.

You can verify it's running by opening another terminal and running:
```bash
ollama list
```

---

## Step 6: Create Data Directory

Create a folder to store your documents:

```bash
# On Windows (PowerShell)
mkdir data

# On Mac/Linux
mkdir data
```

Or create it manually in your file explorer.

---

## Step 7: Add Your Documents (Optional)

Place your PDF or CSV files in the `data/` folder:
- PDF files: `.pdf` extension
- CSV files: `.csv` extension

You can also upload files through the web interface later.

---

## Step 8: Run the Application

With Ollama running in one terminal, open another terminal:

### On Windows:
```powershell
# Navigate to the project folder
cd E:\backend\RAG\pdf-rag

# Run Streamlit
python -m streamlit run streamlit_app.py
```

### On Mac/Linux:
```bash
# Navigate to the project folder
cd /path/to/RAG/pdf-rag

# Run Streamlit
python -m streamlit run streamlit_app.py
```

---

## Step 9: Access the Application

After running the command, you should see:

```
You can now view your Streamlit app in your browser.

Local URL: http://localhost:8501
Network URL: http://192.168.x.x:8501
```

1. The app should automatically open in your browser
2. If not, manually open: **http://localhost:8501**

---

## 🎉 You're Ready!

The application should now be running. Here's what you can do:

1. **Upload Documents**: Use the sidebar to upload PDF or CSV files
2. **Select Documents**: Choose which documents to search (or search all)
3. **Ask Questions**: Type questions in the chat input at the bottom
4. **View History**: Scroll through your conversation history

---

## Troubleshooting

### Issue: "streamlit is not recognized"
**Solution:** Use `python -m streamlit run streamlit_app.py` instead

### Issue: "Ollama connection error"
**Solution:** 
- Make sure Ollama is running: `ollama serve`
- Check if the model is installed: `ollama list`
- If not, install it: `ollama pull llama3.2:3b`

### Issue: "No module named 'xxx'"
**Solution:** 
- Reinstall dependencies: `pip install -r requirements.txt`

### Issue: "Port 8501 already in use"
**Solution:** 
- Stop the previous Streamlit instance (Ctrl+C)
- Or use a different port: `streamlit run streamlit_app.py --server.port 8502`

### Issue: "spaCy model not found"
**Solution:** 
- Install it: `python -m spacy download en_core_web_sm`
- Or continue without it (the app will work, just with less text processing)

---

## Quick Start Checklist

- [ ] Clone/copy the repository
- [ ] Install dependencies: `pip install -r requirements.txt`
- [ ] Install Ollama from https://ollama.ai
- [ ] Pull model: `ollama pull llama3.2:3b`
- [ ] Start Ollama: `ollama serve` (keep running)
- [ ] Create `data/` folder (optional - can upload via UI)
- [ ] Run app: `python -m streamlit run streamlit_app.py`
- [ ] Open browser to http://localhost:8501

---

## Project Structure

```
pdf-rag/
├── streamlit_app.py      # Main Streamlit application
├── app.py                # CLI version (optional)
├── requirements.txt      # Python dependencies
├── data/                 # Your documents go here
├── chroma_db/           # Vector database (auto-created)
└── SETUP_GUIDE.md       # This file
```

---

## Need Help?

If you encounter any issues:
1. Check the error message in the terminal
2. Verify all prerequisites are installed
3. Make sure Ollama is running
4. Check that your documents are in the `data/` folder

Happy querying! 🚀

