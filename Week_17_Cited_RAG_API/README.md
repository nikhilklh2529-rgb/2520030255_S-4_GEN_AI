# Week 17 — Cited RAG API

Run a FastAPI RAG endpoint with source citations and optional local Ollama generation.

## Run in VS Code (Windows PowerShell)

Open this folder in VS Code, then open a terminal.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

Open http://127.0.0.1:8000/docs and test POST /ask with {"question":"What is retrieval augmented generation?","k":3}. Ollama is optional. Install it and run ollama pull llama3.2 for generated answers. Without it, the API returns retrieved text. The original API does not reliably refuse unsupported questions; see Week 18.

Python 3.10+ is recommended. Sentence Transformers downloads its model on first use where required. Keep the data folder beside main.py.
