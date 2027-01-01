# Week 16 — Retrieval Evaluation

Compare chunk sizes and k using Hit Rate and MRR on labeled questions.

## Run in VS Code (Windows PowerShell)

Open this folder in VS Code, then open a terminal.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

Edit EVALUATION_SET in main.py to match your own data. The supplied labels are examples.

Python 3.10+ is recommended. Sentence Transformers downloads its model on first use where required. Keep the data folder beside main.py.
