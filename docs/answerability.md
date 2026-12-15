# Local extractive reader experiment

The optional reader is deepset's MiniLM-L12-H384 model fine-tuned on SQuAD 2.0 for
extractive question answering. Deepset publishes the checkpoint under CC BY 4.0. The loader
uses local Safetensors weights, and the fetch utility verifies every pinned input file.
[Deepset Model Card](https://huggingface.co/deepset/minilm-uncased-squad2).

The retriever ranks active evidence. The reader compares its best valid start-and-end
token span against the null score, excludes question tokens, and returns an original
substring of the chosen excerpt. The one-candidate implementation gives retrieval control
over source selection. A three-candidate ablation lets the reader rerank the top three
sources by span support. Both thresholds are fitted using the 36 existing calibration cases
and the existing cost of three wrong answers per one correct answer point. Questions over
the reader's 128-token input budget can still receive related records to review.

| Query set | Answerable and unsupported | Original gate, correct sources / unsupported accepted | One-candidate reader | Three-candidate reader |
| --- | --- | --- | --- | --- |
| Original test | 18 and 16 | 2 / 1 | 9 / 0 | 6 / 0 |
| Answerability challenge | 14 and 16 | 0 / 0 | 5 / 1 | 5 / 1 |
| Source-authority probes | 12 and 12 | 4 / 1 | 3 / 2 | 3 / 2 |

On the first two splits, reranking supplied the wrong source for two and four answerable
questions respectively. The one-candidate reader supplied zero wrong sources on those
splits and two on the probes. The one-candidate margin cutoff was 4.8860 in the reference run.
Positive credit measures returning the expected source. A short extracted span can still
omit part of an answer.

The original test is a historical comparison. The challenge questions were prepared before
the first reader evaluation. A second local synthetic probe set was authored after that
exploratory evaluation and fixed before comparing one and three candidates. These are
author-created fixtures that check scope failures and overlap. Independent question authors
and response-level span judgments are needed for broader evidence.

The optional backend is useful for inspecting the coverage and error trade-off. Cross-source
requests and questions about facts outside the library remain a weakness, especially on the
probe set. The conservative retrieval gate is the recommended mode for the default demo.
