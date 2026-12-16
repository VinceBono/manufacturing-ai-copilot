"""Evaluate complete requests and quote-level support on held-out synthetic questions."""

import argparse
import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from copilot import (
    DATA,
    WRONG_ANSWER_COST,
    Answer,
    Query,
    SearchIndex,
    SourceId,
    Text,
    fit_policy,
    load_cases,
)
from evaluate_copilot import normalize
from review_encoder import FILES, MODEL_ID, MODEL_REVISION
from reviewed_lookup import ReviewedLookup, review_questions


class GroundTruth(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: SourceId
    required_phrases: tuple[Text, ...] = Field(min_length=1)


class QuestionLabel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    query: Query
    expected: GroundTruth | None


class EvaluationCase(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: SourceId
    questions: tuple[QuestionLabel, ...] = Field(min_length=1, max_length=5)


def load_evaluation(
    contents: bytes, index: SearchIndex, ids: set[str], reserved_queries: set[str]
) -> tuple[EvaluationCase, ...]:
    cases = TypeAdapter(tuple[EvaluationCase, ...]).validate_json(contents)
    questions = [question for case in cases for question in case.questions]
    keys = [normalize(question.query) for question in questions]
    test_ids = {case.case_id for case in cases}
    if (
        len(test_ids) != len(cases)
        or test_ids & ids
        or len(set(keys)) != len(keys)
        or set(keys) & reserved_queries
    ):
        raise ValueError("Held-out questions and case IDs must be distinct from fitting inputs.")
    sources = {passage.source_id: normalize(passage.excerpt) for passage in index.passages}
    found_supported = found_unsupported = False
    for item in questions:
        if item.expected is None:
            found_unsupported = True
            continue
        expected = item.expected
        found_supported = True
        if expected.source_id not in sources or not all(
            normalize(phrase) in sources[expected.source_id] for phrase in expected.required_phrases
        ):
            raise ValueError(
                f"Held-out label is unsupported by active source {expected.source_id}."
            )
    if not (found_supported and found_unsupported):
        raise ValueError("The evaluation needs both supported and unsupported questions.")
    return cases


def judge(index: SearchIndex, label: GroundTruth | None, answer: Answer) -> str:
    if answer.status != "answered":
        return "abstained"
    if label is None:
        return "unsupported_answer"
    reference = answer.citation
    if reference is None or reference.source_id != label.source_id:
        return "wrong_source"
    source = index.sources.get((reference.source_id, reference.revision))
    shown = answer.answer_span or answer.evidence
    if (
        source is None
        or answer.evidence != source.excerpt
        or not shown
        or shown not in source.excerpt
    ):
        return "ungrounded_quote"
    normalized = normalize(shown)
    if not all(normalize(phrase) in normalized for phrase in label.required_phrases):
        return "incomplete_quote"
    return "correct"


def score(
    index: SearchIndex, cases: tuple[EvaluationCase, ...], decide: Callable[[str], Answer]
) -> dict:
    requests = []
    for case in cases:
        result = review_questions(tuple(question.query for question in case.questions), decide)
        items = [
            {
                "question": label.query,
                "expected": label.expected.model_dump() if label.expected is not None else None,
                "decision": answer.status,
                "returned_source": answer.citation.source_id if answer.citation else None,
                "returned_revision": answer.citation.revision if answer.citation else None,
                "returned_quote": answer.answer_span or answer.evidence,
                "abstention_reason": answer.reason,
                "judgment": judge(index, label.expected, answer),
            }
            for label, answer in zip(case.questions, result.results, strict=True)
        ]
        requests.append(
            {
                "case_id": case.case_id,
                "status": result.status,
                "fully_supported": all(item["expected"] is not None for item in items),
                "fully_correct": all(item["judgment"] == "correct" for item in items),
                "questions": items,
            }
        )
    items = [item for request in requests for item in request["questions"]]
    judgments = [item["judgment"] for item in items]
    supported = sum(item["expected"] is not None for item in items)
    fully_supported = sum(request["fully_supported"] for request in requests)
    return {
        "requests": len(requests),
        "fully_supported_requests": fully_supported,
        "fully_correct_requests": sum(request["fully_correct"] for request in requests),
        "requests_incorrectly_marked_complete": sum(
            request["status"] == "answered" and not request["fully_correct"] for request in requests
        ),
        "requests_with_unsupported_questions": len(requests) - fully_supported,
        "unsupported_requests_marked_complete": sum(
            request["status"] == "answered" and not request["fully_supported"]
            for request in requests
        ),
        "supported_questions": supported,
        "correct_quotes": judgments.count("correct"),
        "wrong_source": judgments.count("wrong_source"),
        "ungrounded_quote": judgments.count("ungrounded_quote"),
        "incomplete_quote": judgments.count("incomplete_quote"),
        "unsupported_questions": len(items) - supported,
        "unsupported_answered": judgments.count("unsupported_answer"),
        "questions_sent_to_review": judgments.count("abstained"),
        "cases": requests,
    }


def evaluate(
    data: Path = DATA, *, model_dir: Path | None = None, encoder_dir: Path | None = None
) -> dict:
    index = SearchIndex.load(data / "corpus.json")
    calibration = load_cases(data / "calibration.json", index)
    catalog, review_calibration = data / "reviewed-answers.json", data / "review-calibration.json"
    reviewed = ReviewedLookup(index, catalog, review_calibration)
    calibration_inputs = (*calibration, *reviewed.calibration)
    reserved = {normalize(question.query) for question in calibration_inputs}
    reserved.update(normalize(q) for passage in index.passages for q in passage.example_questions)
    reserved.update(
        normalize(q) for fact in reviewed.facts.values() for q in fact.example_questions
    )
    contents = (data / "review-test.json").read_bytes()
    cases = load_evaluation(contents, index, {c.case_id for c in calibration_inputs}, reserved)
    original = fit_policy(index, calibration)
    results = {
        "retrieval_gate": score(index, cases, lambda query: original.decide(index.rank(query))),
        "reviewed_tfidf": score(index, cases, reviewed.decide),
    }
    metadata = {
        "provenance": "synthetic",
        "corpus_sha256": index.digest,
        "reviewed_answers_sha256": reviewed.catalog_sha256,
        "review_calibration_sha256": reviewed.calibration_sha256,
        "review_test_sha256": hashlib.sha256(contents).hexdigest(),
        "review_calibration_cases": len(reviewed.calibration),
        "approved_answers": len(reviewed.facts),
        "wrong_answer_cost": WRONG_ANSWER_COST,
        "reviewed_policy": asdict(reviewed.policy),
        "versions": {"numpy": version("numpy"), "scikit-learn": version("scikit-learn")},
    }
    if model_dir is not None:
        from extractive_qa import LocalReader, decide_extractive, fit_reader_threshold

        reader = LocalReader(model_dir)
        threshold = fit_reader_threshold(index, reader, calibration)

        def read(query: str) -> Answer:
            hits = index.rank(query)
            return decide_extractive(hits, reader.read(query, hits[:1]), threshold)

        results["extractive_reader"] = score(index, cases, read)
        metadata["reader_weights_sha256"] = reader.weights_sha256
        metadata["reader_threshold"] = threshold
    if encoder_dir is not None:
        semantic = ReviewedLookup(index, catalog, review_calibration, encoder_directory=encoder_dir)
        results["reviewed_minilm"] = score(index, cases, semantic.decide)
        metadata["review_encoder"] = {
            "model_id": MODEL_ID,
            "revision": MODEL_REVISION,
            "weights_sha256": FILES["model.safetensors"],
            "policy": asdict(semantic.policy),
        }
    if model_dir is not None or encoder_dir is not None:
        metadata["versions"].update(
            {"torch": version("torch"), "transformers": version("transformers")}
        )
    return {**metadata, "results": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, help="Also measure the existing CPU reader.")
    parser.add_argument("--review-encoder", type=Path, help="Also measure frozen MiniLM matching.")
    parser.add_argument("--output", type=Path, default=Path("artifacts/reviewed-evaluation.json"))
    args = parser.parse_args()
    result = evaluate(model_dir=args.model_dir, encoder_dir=args.review_encoder)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for name, row in result["results"].items():
        print(
            f"{name} | {row['correct_quotes']}/{row['supported_questions']} correct quotes | "
            f"{row['unsupported_answered']}/{row['unsupported_questions']} unsupported answered | "
            f"{row['fully_correct_requests']}/{row['fully_supported_requests']} complete"
        )
    print(args.output)


if __name__ == "__main__":
    main()
