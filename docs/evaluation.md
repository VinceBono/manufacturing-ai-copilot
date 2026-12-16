# Evidence retrieval and abstention

The fictional corpus describes where to find maintenance records such as completed inspections,
work-order notes and charger history. It includes one retired revision. The index and citation
route use active revisions. The service returns exact recorded text through one lookup.

```mermaid
flowchart TD
    A[Active passage revisions] --> B[Ranked evidence]
    C[User question] --> B
    B --> D[Score and margin gate]
    D --> E[Exact passage with citation]
    D --> F[Related records for manual review]
```

## Scoring and protocol

- The word-overlap baseline uses word unigram and bigram TF-IDF cosine scores on passage text.
- Hybrid ranking combines word cosine with character n-gram cosine at 75% and 25%. It then
  combines the resulting passage-text score at 45% with the passage's highest authored
  example-question score at 55%. Examples express the scope of each record.
- The evidence gate considers the top score and its margin above the runner-up. It selects lower
  bounds from the 36 calibration cases to maximize one point per correct response minus three
  per unsupported or wrong-source response. Ties prefer fewer errors, then more correct
  responses, then stricter thresholds.
- The 34 held-out queries have separate identifiers and distinct normalized text from the
  calibration set and indexed examples. Test labels are used for evaluation. The app starts
  using only the corpus and calibration files.

The baseline and hybrid scores use the same passage revisions. The difference combines
character similarity and approved example questions. A separate ablation would be needed to
isolate either change. Use the generated JSON to inspect individual rankings, related records,
and the exact SHA-256 identifiers of the three input files.

## Findings

All three comparisons retrieved the expected source within the first three candidates for
18 of 18 answerable queries. Ungated matching returned evidence for many unsupported questions.
Hybrid abstention withheld an answer on 15 of 16 unsupported questions and 16 of 18 answerable
questions. The expected source appeared in the related records for each of those 16
answerable abstentions.

The unsupported question that passed the gate asked for intake and closeout fields without
identifying a specific request type. The system returned an intake passage. This is an example
of a relevant excerpt that answers only part of an ambiguous question. Further evaluation should
label multi-part questions separately and test coverage on independently authored maintenance
queries. The fixture results describe this synthetic corpus and small test split.

## Reproduction

```bash
python evaluate_copilot.py --output artifacts/evaluation.json
```

Use Python 3.12 with the Linux reference constraints for direct comparison.
The benchmark retains response status and source IDs per case in the JSON.
The browser's related-source handoff is a separate interaction from supplying an answer.

- [scikit-learn TF-IDF vectorizer reference](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html)
- [Microsoft guidance on retrieval evaluation](https://learn.microsoft.com/en-us/azure/foundry/concepts/evaluation-evaluators/rag-evaluators)
