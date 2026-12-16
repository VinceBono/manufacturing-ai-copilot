"""Benchmark active-source retrieval and abstention on held-out synthetic queries."""

import argparse
import hashlib
import json
import re
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

from copilot import (
    DATA,
    WRONG_ANSWER_COST,
    LabeledQuery,
    Mode,
    ReviewPolicy,
    SearchIndex,
    fit_policy,
    load_cases,
)


def normalize(text: str) -> str:
    """Canonical form for duplicate checks across evaluation splits."""
    return " ".join(re.findall(r"\w+", text.casefold()))


def score(
    index: SearchIndex, cases: tuple[LabeledQuery, ...], mode: Mode, policy: ReviewPolicy
) -> dict[str, Any]:
    rows = []
    for case in cases:
        hits = index.rank(case.query, mode=mode)
        result = policy.decide(hits)
        top_three = [hit.passage.source_id for hit in hits[:3]]
        rows.append(
            {
                "case_id": case.case_id,
                "query": case.query,
                "expected_source": case.expected_source,
                "top_three": top_three,
                "returned_source": result.citation.source_id if result.citation else None,
                "related_sources": [source.source_id for source in result.related_sources or ()],
                "abstention_reason": result.reason,
            }
        )
    return summarize(rows)


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    supported = [row for row in rows if row["expected_source"] is not None]
    unsupported = [row for row in rows if row["expected_source"] is None]
    answers = [row for row in rows if row["returned_source"] is not None]
    correct = sum(row["returned_source"] == row["expected_source"] for row in answers)
    unsupported_answered = sum(row["returned_source"] is not None for row in unsupported)
    return {
        "answerable_queries": len(supported),
        "unsupported_queries": len(unsupported),
        "retrieval_recall_at_3": sum(
            row["expected_source"] in row["top_three"] for row in supported
        )
        / len(supported),
        "answered_queries": len(answers),
        "correctly_answered": correct,
        "wrong_source_on_answerable": len(answers) - correct - unsupported_answered,
        "unsupported_answered": unsupported_answered,
        "answerable_abstentions_with_expected_source": sum(
            row["expected_source"] in row["related_sources"] for row in supported
        ),
        "answer_precision": correct / len(answers) if answers else None,
        "answerable_coverage": correct / len(supported),
        "unsupported_abstention_rate": 1 - unsupported_answered / len(unsupported),
        "cases": rows,
    }


def evaluate(data: Path = DATA) -> dict[str, Any]:
    index = SearchIndex.load(data / "corpus.json")
    calibration_path, test_path = data / "calibration.json", data / "test.json"
    calibration, test = load_cases(calibration_path, index), load_cases(test_path, index)
    if {case.case_id for case in calibration} & {case.case_id for case in test}:
        raise ValueError("Calibration and test case IDs must be disjoint.")
    calibration_queries = {normalize(case.query) for case in calibration}
    approved_examples = {normalize(q) for p in index.passages for q in p.example_questions}
    held_out_queries = {normalize(case.query) for case in test}
    if (
        held_out_queries & (calibration_queries | approved_examples)
        or len(calibration_queries) != len(calibration)
        or len(held_out_queries) != len(test)
    ):
        raise ValueError("Duplicate query text in calibration, test, or indexed examples.")

    fitted = fit_policy(index, calibration)
    any_overlap = ReviewPolicy(0.0, 0.0)
    return {
        "data_source": "synthetic",
        "corpus_version": index.version,
        "corpus_sha256": index.digest,
        "calibration_sha256": hashlib.sha256(calibration_path.read_bytes()).hexdigest(),
        "test_sha256": hashlib.sha256(test_path.read_bytes()).hexdigest(),
        "calibration_cases": len(calibration),
        "test_cases": len(test),
        "versions": {"numpy": version("numpy"), "scikit-learn": version("scikit-learn")},
        "calibration": {
            "wrong_answer_cost": WRONG_ANSWER_COST,
            "policy": asdict(fitted),
            "metrics": score(index, calibration, "hybrid", fitted),
        },
        "held_out": {
            "word_overlap": score(index, test, "word", any_overlap),
            "hybrid_overlap": score(index, test, "hybrid", any_overlap),
            "hybrid_with_abstention": score(index, test, "hybrid", fitted),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/evaluation.json"))
    args = parser.parse_args()
    report = evaluate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, metrics in report["held_out"].items():
        print(
            f"{name} | {metrics['correctly_answered']}/{metrics['answerable_queries']} correct | "
            f"{metrics['unsupported_answered']}/{metrics['unsupported_queries']} unsupported answered"
        )
    print(args.output)


if __name__ == "__main__":
    main()
