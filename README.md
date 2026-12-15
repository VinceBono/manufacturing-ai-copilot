# Manufacturing AI Copilot

A local evidence lookup service for a fictional maintenance records library. An answer
contains an exact excerpt, a source ID, and the revision that supplied it. When the evidence
gate abstains, the interface lets a reader inspect up to three related records.

## Run locally

Use Python 3.12. The constraints reproduce the reference Linux x86_64 environment.
Other platforms can install `requirements.txt` without the Linux constraints.

```bash
python -m venv .venv
# Activate the virtual environment.
python -m pip install -r requirements.txt -c constraints-py312-linux.txt
python -m pytest -q
python evaluate_copilot.py
python -m uvicorn copilot_api:app --host 127.0.0.1 --port 8000
```

Open [the local interface](http://127.0.0.1:8000/) or [the API reference](http://127.0.0.1:8000/docs).
The interface includes examples for both an exact source quote and a related-source handoff.

```bash
curl http://127.0.0.1:8000/v1/ask \
  -H 'Content-Type: application/json' \
  -d '{"query":"How do I locate a previous battery charging session?"}'
```

Use the returned citation URL to resolve the excerpt by exact source and revision.
The original three-document TF-IDF example remains available with `python demo.py`.

## Reference evaluation

The prototype indexed 11 active synthetic passages and tested 34 held-out questions after
choosing the policy on 36 separate calibration questions.

| Approach | Correctly answered | Unsupported questions answered |
| --- | ---: | ---: |
| Word overlap without a score gate | 18/18 | 12/16 |
| Hybrid overlap without a score gate | 18/18 | 16/16 |
| Hybrid retrieval with abstention | 2/18 | 1/16 |

All 16 answerable questions that triggered abstention still offered the expected record as
a related source. Inspecting related records is a human review step. One unsupported question
passed the gate, so the measured evidence supports an evidence-review prototype with limited
automatic coverage. [Evaluation details](docs/evaluation.md) · [Security and scope](SECURITY.md).

## Optional local extractive reader

The original retrieval gate is the default. An opt-in MiniLM reader evaluates the
top retrieved passage, identifies an exact answer span and can abstain when its
null-answer margin is low. The extractor runs locally with the pinned public checkpoint.

```bash
python -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu 'torch==2.15.0+cpu'
python -m pip install -r requirements-qa.txt -c constraints-qa-py312-linux.txt
python fetch_reader.py
python evaluate_answerability.py --model-dir models/minilm-squad2
COPILOT_READER_MODEL=models/minilm-squad2 python -m uvicorn copilot_api:app --host 127.0.0.1 --port 8000
```

On the original synthetic test, the opt-in reader found the expected source for 9 of 18
answerable questions, up from 2. On a separate scope probe, it found fewer correct sources
than the default and accepted more unsupported questions. [Reader comparisons and attribution](docs/answerability.md).

## License

[MIT](LICENSE). The example catalog, record text and questions were written for this demonstration.
