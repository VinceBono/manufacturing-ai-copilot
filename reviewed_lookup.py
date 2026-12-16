"""Retrieve reviewed facts and cite the active passages that contain them."""

import hashlib
import re
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, TypeAdapter

from copilot import (
    Answer,
    Citation,
    Corpus,
    LabeledQuery,
    Passage,
    Query,
    Ranker,
    SearchIndex,
    SourceId,
    Text,
    cite,
    fit_policy,
)
from request_scope import requests_an_action
from review_encoder import SemanticAnswerIndex


class ReviewedFact(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    answer_id: SourceId
    source_id: SourceId
    revision: PositiveInt
    quote: Text
    example_questions: tuple[Query, ...] = Field(min_length=1)


class CalibrationQuestion(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: SourceId
    query: Query
    expected_answer: SourceId | None


class ReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    questions: tuple[Query, ...] = Field(min_length=1, max_length=5)


class ReviewedQuestion(Answer):
    question: Query


class ReviewResult(BaseModel):
    status: Literal["answered", "review_required"]
    results: tuple[ReviewedQuestion, ...]


def review_questions(questions: tuple[str, ...], decide: Callable[[str], Answer]) -> ReviewResult:
    results = tuple(
        ReviewedQuestion(question=question, **decide(question).model_dump())
        for question in questions
    )
    status = (
        "answered" if all(result.status == "answered" for result in results) else "review_required"
    )
    return ReviewResult(status=status, results=results)


class ReviewedLookup:
    """Match questions against approved examples, with the same calibration rule as retrieval."""

    def __init__(
        self,
        source_index: SearchIndex,
        catalog_path: Path,
        calibration_path: Path,
        *,
        encoder_directory: Path | None = None,
    ):
        catalog_bytes = catalog_path.read_bytes()
        calibration_bytes = calibration_path.read_bytes()
        facts = TypeAdapter(tuple[ReviewedFact, ...]).validate_json(catalog_bytes)
        calibration = TypeAdapter(tuple[CalibrationQuestion, ...]).validate_json(calibration_bytes)
        self.catalog_sha256 = hashlib.sha256(catalog_bytes).hexdigest()
        self.calibration_sha256 = hashlib.sha256(calibration_bytes).hexdigest()
        self.calibration = calibration
        self.facts = {fact.answer_id: fact for fact in facts}
        if not self.facts or len(self.facts) != len(facts):
            raise ValueError("The reviewed catalog requires nonempty, unique answer IDs.")
        labels = {case.expected_answer for case in calibration}
        if (
            len({case.case_id for case in calibration}) != len(calibration)
            or not (labels - {None})
            or None not in labels
            or not (labels - {None}) <= self.facts.keys()
        ):
            raise ValueError("Review calibration needs unique cases, known answer IDs, and misses.")

        self._sources = {}
        indexed = []
        for fact in facts:
            source = source_index.sources.get((fact.source_id, fact.revision))
            if source is None or fact.quote not in source.excerpt:
                raise ValueError(f"{fact.answer_id} must quote an active source revision verbatim.")
            self._sources[fact.answer_id] = source
            indexed.append(
                Passage(
                    source_id=fact.answer_id,
                    revision=fact.revision,
                    active=True,
                    title=source.title,
                    excerpt=fact.quote,
                    example_questions=fact.example_questions,
                )
            )
        corpus = Corpus(
            provenance="synthetic", version=source_index.version, passages=tuple(indexed)
        )
        self._index: Ranker = (
            SemanticAnswerIndex(corpus, encoder_directory)
            if encoder_directory is not None
            else SearchIndex(corpus, self.catalog_sha256)
        )
        self.policy = fit_policy(
            self._index,
            tuple(
                LabeledQuery(
                    case_id=case.case_id, query=case.query, expected_source=case.expected_answer
                )
                for case in calibration
            ),
        )

    def decide(self, query: str) -> Answer:
        """Return one approved quote and its canonical source, or send the question to review."""
        if re.search(r"\?\s*[\w]", query):
            return Answer(status="abstained", reason="compound_question")
        if requests_an_action(query):
            return Answer(status="abstained", reason="action_requested")
        hits = self._index.rank(query)
        result = self.policy.decide(hits)
        if result.citation:
            answer_id = result.citation.source_id
            source = self._sources[answer_id]
            return Answer(
                status="answered",
                evidence=source.excerpt,
                answer_span=self.facts[answer_id].quote,
                citation=cite(source),
            )
        related: dict[str, Citation] = {}
        for hit in hits:
            citation = cite(self._sources[hit.passage.source_id])
            related.setdefault(citation.source_id, citation)
            if len(related) == 3:
                break
        return Answer(
            status="abstained",
            reason=result.reason,
            related_sources=tuple(related.values()) or None,
        )
