"""Compare LLM-written, quote-verified answers with the retrieval gate on held-out queries.

Needs a model: `--provider anthropic` (ANTHROPIC_API_KEY or `ant auth login`) or
`--provider ollama` (a local Ollama server). Not run in CI because it calls a model.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from copilot import DATA, SearchIndex, fit_policy, load_cases
from evaluate_copilot import score, summarize
from grounded_answer import Generator, decide_generated, load_generator


def score_generated(index: SearchIndex, cases, generator: Generator) -> dict[str, Any]:
    rows = []
    for case in cases:
        hits = index.rank(case.query)
        result = decide_generated(case.query, hits, generator)
        rows.append(
            {
                "case_id": case.case_id,
                "query": case.query,
                "expected_source": case.expected_source,
                "top_three": [hit.passage.source_id for hit in hits[:3]],
                "returned_source": result.citation.source_id if result.citation else None,
                "related_sources": [source.source_id for source in result.related_sources or ()],
                "abstention_reason": result.reason,
                "generated_answer": result.generated_answer,
                "quotes": list(result.quotes or ()),
            }
        )
    report = summarize(rows)
    report["abstention_reasons"] = dict(
        Counter(row["abstention_reason"] for row in rows if row["abstention_reason"])
    )
    return report


def evaluate(generator: Generator, data: Path = DATA) -> dict[str, Any]:
    index = SearchIndex.load(data / "corpus.json")
    calibration = load_cases(data / "calibration.json", index)
    test = load_cases(data / "test.json", index)
    gate_metrics = score(index, test, "hybrid", fit_policy(index, calibration))
    return {
        "data_source": "synthetic",
        "corpus_sha256": index.digest,
        "generator": generator.name,
        "held_out": {
            "retrieval_gate": {k: v for k, v in gate_metrics.items() if k != "cases"},
            "generated_with_quote_check": score_generated(index, test, generator),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("anthropic", "ollama"), required=True)
    parser.add_argument("--model", help="Override the provider's default model.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = evaluate(load_generator(args.provider, args.model))
    output = args.output or Path(f"artifacts/generation-{args.provider}.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, metrics in report["held_out"].items():
        print(
            f"{name} | {metrics['correctly_answered']}/{metrics['answerable_queries']} correct | "
            f"{metrics['unsupported_answered']}/{metrics['unsupported_queries']} unsupported "
            f"answered | {metrics['wrong_source_on_answerable']} wrong source"
        )
    print(output)


if __name__ == "__main__":
    main()
