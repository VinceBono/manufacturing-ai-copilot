# manufacturing-ai-copilot

TF-IDF retrieval with document IDs and zero-overlap abstention. This is a retrieval baseline, not yet RAG or an LLM. Fictional documents are not operational safety instructions.

## Run

```bash
python -m venv .venv
# Activate the environment before installing dependencies.
pip install -r requirements.txt
python -m pytest -q
python demo.py
```

CI configured; results require verification. MIT license. AI-assisted educational prototype.
