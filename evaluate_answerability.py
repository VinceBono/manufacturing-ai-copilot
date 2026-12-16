"""Re-evaluate the evidence gate with an optional local extractive QA reader."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from typing import Any, Literal

from pydantic import TypeAdapter

from copilot import DATA, LabeledQuery, SearchIndex, fit_policy, load_cases
from evaluate_copilot import normalize, score, summarize
from extractive_qa import LocalReader, decide_extractive, fit_reader_threshold


class ChallengeCase(LabeledQuery):
    kind: Literal[
        "answerable", "out-of-scope", "live-record", "multiple-intents", "requested-action"
    ]


def score_reader(
    index: SearchIndex,
    reader: LocalReader,
    cases: tuple[LabeledQuery, ...],
    threshold: float,
    *,
    candidate_count: int,
) -> dict[str, Any]:
    rows = []
    for case in cases:
        hits = index.rank(case.query)
        reading = reader.read(case.query, hits[:candidate_count])
        answer = decide_extractive(hits, reading, threshold)
        rows.append(
            {
                "case_id": case.case_id,
                "query": case.query,
                "expected_source": case.expected_source,
                "top_three": [hit.passage.source_id for hit in hits[:3]],
                "returned_source": answer.citation.source_id if answer.citation else None,
                "related_sources": [source.source_id for source in answer.related_sources or ()],
                "abstention_reason": answer.reason,
                "answer_span": answer.answer_span,
                "reader_support": reading.span.support if reading else None,
            }
        )
    return summarize(rows)


def run(model: Path, data: Path = DATA) -> dict[str, Any]:
    index = SearchIndex.load(data / "corpus.json")
    calibration = load_cases(data / "calibration.json", index)
    test = load_cases(data / "test.json", index)
    challenge_files = {
        "challenge": data / "answerability-challenge.json",
        "source_authority_probes": data / "source-authority-probes.json",
    }
    datasets = {"original_test": test}
    for name, path in challenge_files.items():
        cases = TypeAdapter(tuple[ChallengeCase, ...]).validate_json(path.read_bytes())
        if not (
            any(case.expected_source is None for case in cases)
            and any(case.expected_source is not None for case in cases)
            and all(
                (
                    case.expected_source in index.source_ids
                    if case.kind == "answerable"
                    else case.expected_source is None
                )
                for case in cases
            )
        ):
            raise ValueError(f"Invalid answerability labels in {path.name}.")
        datasets[name] = cases
    fixtures = [*calibration, *(case for cases in datasets.values() for case in cases)]
    approved = {
        normalize(question) for passage in index.passages for question in passage.example_questions
    }
    if len({normalize(case.query) for case in fixtures}) != len(fixtures):
        raise ValueError("Calibration, test and challenge queries must be distinct.")
    if len({case.case_id for case in fixtures}) != len(fixtures):
        raise ValueError("Evaluation case IDs must be distinct across splits.")
    if approved & {normalize(case.query) for cases in datasets.values() for case in cases}:
        raise ValueError("Held-out queries cannot duplicate examples in the index.")

    reader = LocalReader(model)
    thresholds = {
        count: fit_reader_threshold(index, reader, calibration, candidate_count=count)
        for count in (1, 3)
    }
    legacy = fit_policy(index, calibration)
    return {
        "corpus_sha256": index.digest,
        "calibration_sha256": hashlib.sha256((data / "calibration.json").read_bytes()).hexdigest(),
        "original_test_sha256": hashlib.sha256((data / "test.json").read_bytes()).hexdigest(),
        "challenge_sha256": {
            name: hashlib.sha256(path.read_bytes()).hexdigest()
            for name, path in challenge_files.items()
        },
        "weights_sha256": reader.weights_sha256,
        "versions": {"transformers": version("transformers"), "torch": version("torch")},
        "reader_threshold_by_candidate_count": thresholds,
        "results": {
            name: {
                "legacy": score(index, cases, "hybrid", legacy),
                **{
                    f"reader_{count}_candidate": score_reader(
                        index, reader, cases, threshold, candidate_count=count
                    )
                    for count, threshold in thresholds.items()
                },
            }
            for name, cases in datasets.items()
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/reader-evaluation.json"))
    args = parser.parse_args()
    report = run(args.model_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for split, methods in report["results"].items():
        for method, result in methods.items():
            print(
                f"{split} {method}: {result['correctly_answered']}/{result['answerable_queries']} "
                f"correct sources; {result['unsupported_answered']}/{result['unsupported_queries']} "
                "unsupported answered"
            )
    print(args.output)


if __name__ == "__main__":
    main()
