# Week 14 — MongoDB Ingestion

Clean and chunk course files with overlap and store metadata in MongoDB. This lab replaces the course_chunks collection contents.

## Run in VS Code (Windows PowerShell)

Open this folder in VS Code, then open a terminal.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

Start MongoDB Community Server first. Default URI is mongodb://localhost:27017/. Set MONGO_URI if needed.

Python 3.10+ is recommended. Sentence Transformers downloads its model on first use where required. Keep the data folder beside main.py.
