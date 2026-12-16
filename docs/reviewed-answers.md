# Reviewed answers and request completeness

The copilot can evaluate up to five separately supplied questions in one request. Catalog entries pair a short approved quotation with an active source ID and revision. Every quote is checked against its source at startup. Each question has an answer or a review result. The request receives `review_required` when any of its questions abstains.

## Run the three comparisons

The CPU-only lexical review runs with the default environment. Install the optional dependencies from the [README](../README.md) to evaluate model comparisons.

```bash
python evaluate_reviewed_lookup.py
python fetch_reader.py
python fetch_review_encoder.py
python evaluate_reviewed_lookup.py --model-dir models/minilm-squad2 --review-encoder models/all-MiniLM-L6-v2
```

The original retrieval gate and one-source extractive reader use the original calibration split. The reviewed lookup evaluates 23 approved quotes from the fictional corpus. Its lexical and frozen MiniLM rankers both use a separate set of 49 calibration questions with 23 supported and 26 unsupported examples. The MiniLM score averages a question's cosine similarity to a quote and its best approved question example. It then applies score and runner-up margin cutoffs. Calibration values one incorrect answer at three correct answers. The model checkpoint is verified by SHA-256 and runs locally. [Pinned MiniLM encoder and attribution](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)

## Scoring

The held-out fixture contains 32 requests and 58 individual questions. Sixteen requests can be answered in full. The other 16 contain at least one unsupported question. Distinct question text is required across the held-out data and fitting inputs. A correct supported answer needs the expected active source and a verbatim quote that includes every annotated fact phrase. A citation with an incomplete answer span counts as an error. A request is fully correct when every question passes. The fixture uses manually authored synthetic questions and literal phrase checks.

| Policy | Complete quotes on 39 supported questions | Answers on 19 unsupported questions | Fully correct requests out of 16 |
| --- | ---: | ---: | ---: |
| Existing retrieval gate | 2 | 4 | 0 |
| Existing one-source extractive reader | 4 | 0 | 1 |
| Reviewed quotes with TF-IDF and action screening | 3 | 0 | 0 |
| Reviewed quotes with frozen MiniLM and action screening | 28 | 0 | 9 |

The extractive reader returned 16 quotes from the correct source that lacked at least one required fact. It marked five requests complete even though at least one returned quote was incomplete. Reviewed MiniLM marked zero requests incorrectly complete. The earlier run answered a request to open a documentation ticket. The current reviewed policies send that request to a person before retrieving evidence. Counts come from a regression rerun of the same fixture, including the previously observed failure.

Both HTTP routes recognize explicit action requests such as creating a ticket, approving a disposition, or changing a record. They still accept questions about how to perform a task. The separate scope regression fixture covers 14 explicit action requests and 14 information requests. The screen recognizes common command forms and the service performs read-only lookups.

This benchmark measures coverage on manually authored synthetic requests. The API expects separate questions. It sends obvious multiple-question strings to review, and phrasing multiple intents within a single question can still test its scope boundary. A deployment evaluation needs independent annotations of quote sufficiency and requests drawn from its own workflows.
