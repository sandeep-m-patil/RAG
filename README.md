# RAG Q&A (PDF & DOCX)

Simple local RAG app using Streamlit + Chroma + Ollama (local LLM).

## Setup

1. **Create and activate a virtual environment (Windows PowerShell)**
   ```powershell
   cd "C:\Users\sande\OneDrive\Desktop\Personal\RAG"
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

2. **Install dependencies**
   ```powershell
   pip install -r requirements.txt
   ```

3. **Start Ollama and pull a model**
   ```powershell
   ollama pull qwen2.5:3b
   ```
   (Make sure the Ollama app/service is running.)

4. **Run the app**
   ```powershell
   streamlit run app.py
   ```

## Usage
- Upload one or more PDF/DOCX files from the sidebar.
- Click **Index uploaded files** to extract, chunk, and store embeddings.
- Ask a question in the main input and click **Ask**.
- The app shows the answer and the source chunks used.

## Notes / Config
- Edit `OLLAMA_MODEL` in `app.py` (or change it in the sidebar) to pick the local model. Default: `qwen2.5:3b`.
- Ollama endpoint: `http://localhost:11434/api/generate`.
- Embeddings: `all-MiniLM-L6-v2` (sentence-transformers).
- Vector DB: Chroma persisted locally in `./chroma_db`.
- Chunking: 150-200 words with 30-word overlap.
- Retrieval: top 5 chunks per question.
- Duplicate files (same content hash) are skipped.
- Files with no extractable text show a warning.
