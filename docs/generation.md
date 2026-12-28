# Quote-checked generated answers

## What changes

`grounded_answer.py` adds an optional answer mode. For each question:

1. The existing hybrid index ranks the active passages. The top three are shown to the model.
2. The model returns a structured draft: a `source_id` from those three passages (or `null`
   to decline), a one- or two-sentence answer, and one to three verbatim quotes.
3. The copilot accepts the draft only if the source was among the candidates, the answer is
   non-empty, and every quote is a run of at least four whole words, in order, from that
   passage. Matching ignores case and punctuation, so a quote cannot start or end mid-word.
4. Otherwise it abstains with `llm_declined`, `unverified_quote` or
   `generator_unavailable`, and lists the three candidates as related records.

An accepted answer still returns the full revisioned excerpt and citation. The web page shows
the verified quotes first and labels the model's sentence as an unverified summary.

When `COPILOT_GENERATOR` is set it replaces the default gate and the optional reader for
`/v1/ask`; `/v1/review` keeps its own matching. Questions and passages are HTML-escaped before
they reach the model, so a question cannot forge a passage. `/v1/ask` and `/v1/review` allow
30 requests per minute per client address (`COPILOT_ASK_LIMIT_PER_MINUTE`) and 120 per minute
across all clients (`COPILOT_GLOBAL_LIMIT_PER_MINUTE`), held in process memory. Run uvicorn with
`--no-proxy-headers` unless a proxy that overwrites `X-Forwarded-For` sits in front; otherwise a
local client can spoof its address. Returned quotes are sliced from the record itself, so
nothing the model writes between quoted words is shown as a quote. Model calls time out after 30 seconds (Claude, one retry) or 60 seconds (Ollama).

Providers: `anthropic` uses the official SDK with `claude-opus-5-5`, structured JSON output and
the server-side refusal fallback (`fallbacks: "default"`). `ollama` calls a local Ollama server
with the same JSON schema at temperature 0.

## Results

Held-out synthetic test set: 18 answerable and 16 unsupported questions. Neither the
calibration questions nor the authored example questions overlap with it. The generator has no
fitted threshold, so calibration data is not used.

| Approach | Correct | Unsupported answered | Wrong source | Abstentions |
| --- | ---: | ---: | ---: | --- |
| Hybrid retrieval with abstention | 2/18 | 1/16 | 0 | score and margin cutoffs |
| Llama 3.1 8B, quote check | 16/18 | 1/16 | 0 | 15 declined, 2 unverified quotes |
| Gemma 4 E4B, quote check | 15/18 | 1/16 | 0 | 14 declined, 4 unverified quotes |

Run on Windows 11, RTX 2070 SUPER, Ollama, temperature 0. The 34 questions took about
45 seconds with Llama 3.1 8B. Ollama output is not bit-for-bit repeatable; an earlier run
before the whole-word check scored 15/18 and 16/18, so treat one case either way as noise.
Claude results are not reported yet.

## Failure cases

- **Missed answerable questions** abstained with `unverified_quote`: Llama on test-11 (which
  contains the misspelling "chargng") and test-18; Gemma on test-09, test-13 and test-17. The
  model chose a source but its quotes did not pass the check. Each miss falls back to related
  records, which is the safe failure.
- **Unsupported answered (1 of 16, both models):** test-33 asks for "the test result for my real
  machine from yesterday". Both models quoted a real record accurately and then claimed it holds
  the user's live result. Llama quoted the work-order closure record ("Open the work-order ID,
  then select its History tab."); Gemma quoted the completed-checks report. The quotes are real;
  the claims are not.

## Limits

- The quote check verifies evidence, not entailment. Test-33 shows the answer sentence can still
  overreach. An entailment or claim-by-claim check is the next step before showing generated
  text without the excerpt beside it.
- The API screens out action requests before any answer mode runs, but that screen does not
  catch test-33, so the API would answer it the same way.
- 34 synthetic questions are a small sample; one case moves a rate by three to six points.
- Results depend on the model, its version and the prompt in `grounded_answer.py`.
