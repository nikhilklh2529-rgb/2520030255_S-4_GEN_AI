# Week 18 — Refusal Evaluation

Test a simple similarity-based refusal path on supported and unsupported questions. This is a heuristic extension; tune the threshold using labeled examples.

## Run in VS Code (Windows PowerShell)

Open this folder in VS Code, then open a terminal.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py
```

This example prints two tests. The threshold is illustrative and can produce false positives or negatives. Ollama is optional; without it the fallback returns retrieved text.

Python 3.10+ is recommended. Sentence Transformers downloads its model on first use where required. Keep the data folder beside main.py.
