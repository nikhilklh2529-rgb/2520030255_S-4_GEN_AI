# Week 15 — Chroma HNSW

Index chunks in Chroma and compare approximate retrieval recall and latency against exact cosine search. This lab recreates its collection.

## Run in VS Code (Windows PowerShell)

Open this folder in VS Code, then open a terminal.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

The Chroma database is created locally. The tiny dataset may produce perfect recall.

Python 3.10+ is recommended. Sentence Transformers downloads its model on first use where required. Keep the data folder beside main.py.
