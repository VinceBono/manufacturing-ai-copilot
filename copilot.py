"""Retrieve and cite approved excerpts from a fictional maintenance library."""

import hashlib
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Annotated, Literal, Protocol

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, StringConstraints, TypeAdapter
from sklearn.feature_extraction.text import TfidfVectorizer

DATA = Path(__file__).resolve().parent / "data"
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
SourceId = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9-]{1,63}$")]
Query = Annotated[str, StringConstraints(strip_whitespace=True, min_length=3, max_length=512)]
Mode = Literal["word", "hybrid"]
WRONG_ANSWER_COST = 3


class Passage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: SourceId
    revision: PositiveInt
    active: bool
    title: Text
    excerpt: Text
    example_questions: tuple[Text, ...] = Field(min_length=1)


class Corpus(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    provenance: Literal["synthetic"]
    version: Text
    passages: tuple[Passage, ...] = Field(min_length=1)


class LabeledQuery(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: SourceId
    query: Query
    expected_source: SourceId | None


class Citation(BaseModel):
    source_id: str
    revision: int
    title: str
    href: str


class Answer(BaseModel):
    status: Literal["answered", "abstained"]
    evidence: str | None = None
    citation: Citation | None = None
    answer_span: str | None = None
    generated_answer: str | None = None
    quotes: tuple[str, ...] | None = None
    reason: (
        Literal[
            "no_match",
            "low_score",
            "close_matches",
            "unsupported_span",
            "compound_question",
            "action_requested",
            "llm_declined",
            "unverified_quote",
            "generator_unavailable",
        ]
        | None
    ) = None
    related_sources: tuple[Citation, ...] | None = None


def cite(passage: Passage) -> Citation:
    return Citation(
        source_id=passage.source_id,
        revision=passage.revision,
        title=passage.title,
        href=f"/v1/sources/{passage.source_id}/{passage.revision}",
    )


@dataclass(frozen=True)
class Hit:
    passage: Passage
    score: float


class Ranker(Protocol):
    def rank(self, query: str) -> tuple[Hit, ...]: ...


@dataclass(frozen=True)
class ReviewPolicy:
    minimum_score: float
    minimum_margin: float

    def decide(self, hits: tuple[Hit, ...]) -> Answer:
        """Return one unchanged excerpt if both validation cutoffs are met."""
        if not hits:
            return Answer(status="abstained", reason="no_match")
        related = tuple(cite(hit.passage) for hit in hits[:3])
        if hits[0].score < self.minimum_score:
            return Answer(status="abstained", reason="low_score", related_sources=related)
        if top_margin(hits) < self.minimum_margin:
            return Answer(status="abstained", reason="close_matches", related_sources=related)
        passage = hits[0].passage
        return Answer(status="answered", evidence=passage.excerpt, citation=cite(passage))


def top_margin(hits: tuple[Hit, ...]) -> float:
    return hits[0].score - (hits[1].score if len(hits) > 1 else 0.0)


class SearchIndex:
    """Index active passage revisions and their authored examples once per startup."""

    def __init__(self, corpus: Corpus, digest: str):
        self.version = corpus.version
        self.digest = digest
        revisions = {(p.source_id, p.revision) for p in corpus.passages}
        if len(revisions) != len(corpus.passages):
            raise ValueError("The corpus contains a duplicate source revision.")
        self.passages = tuple(
            sorted((p for p in corpus.passages if p.active), key=lambda p: p.source_id)
        )
        self.sources = {(p.source_id, p.revision): p for p in self.passages}
        self.source_ids = frozenset(p.source_id for p in self.passages)
        if not self.passages or len(self.source_ids) != len(self.passages):
            raise ValueError(
                "Indexing requires an active passage and one active revision per source."
            )

        texts = [f"{p.title}. {p.excerpt}" for p in self.passages]
        examples = [q for p in self.passages for q in p.example_questions]
        self._example_offsets = np.cumsum([0, *(len(p.example_questions) for p in self.passages)])[
            :-1
        ]
        self._word = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        self._char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        documents = texts + examples
        self._word_matrix = self._word.fit_transform(documents)
        self._char_matrix = self._char.fit_transform(documents)

    @classmethod
    def load(cls, path: Path) -> "SearchIndex":
        contents = path.read_bytes()
        return cls(Corpus.model_validate_json(contents), hashlib.sha256(contents).hexdigest())

    def rank(self, query: str, mode: Mode = "hybrid") -> tuple[Hit, ...]:
        """Score each passage against the query with stable source ordering on ties."""
        word = (self._word_matrix @ self._word.transform([query]).T).toarray().ravel()
        count = len(self.passages)
        scores = word[:count]
        if mode == "hybrid":
            char = (self._char_matrix @ self._char.transform([query]).T).toarray().ravel()
            combined = 0.75 * word + 0.25 * char
            # Approved example questions favor the requested task as well as its topic.
            examples = np.maximum.reduceat(combined[count:], self._example_offsets)
            scores = 0.45 * combined[:count] + 0.55 * examples
        scores = np.clip(scores, 0.0, 1.0)
        return tuple(
            Hit(self.passages[index], float(scores[index]))
            for index in np.argsort(-scores, kind="stable")
            if scores[index] > 0
        )


def load_cases(path: Path, index: SearchIndex) -> tuple[LabeledQuery, ...]:
    """Read labeled queries and check that positive labels name active evidence."""
    cases = TypeAdapter(tuple[LabeledQuery, ...]).validate_json(path.read_bytes())
    if len({case.case_id for case in cases}) != len(cases):
        raise ValueError(f"Duplicate case ID in {path.name}.")
    positives = {case.expected_source for case in cases if case.expected_source is not None}
    if not positives or all(case.expected_source is not None for case in cases):
        raise ValueError(f"{path.name} must include answerable and unsupported questions.")
    if not positives <= index.source_ids:
        raise ValueError(f"{path.name} labels evidence outside the active index.")
    return cases


def fit_policy(index: Ranker, calibration: tuple[LabeledQuery, ...]) -> ReviewPolicy:
    """Choose score and margin cutoffs from calibration queries only."""
    records = [
        (hits[0].score, top_margin(hits), hits[0].passage.source_id == case.expected_source)
        for case in calibration
        if (hits := index.rank(case.query))
    ]
    scores = {score for score, _, _ in records} | {1.000001}
    margins = {margin for _, margin, _ in records} | {0.0}

    def utility(cutoffs: tuple[float, float]) -> tuple[int, int, int, float, float]:
        score_floor, margin_floor = cutoffs
        accepted = [
            correct
            for score, margin, correct in records
            if score >= score_floor and margin >= margin_floor
        ]
        correct = sum(accepted)
        wrong = len(accepted) - correct
        # Favor human review over sending an unsupported answer.
        return correct - WRONG_ANSWER_COST * wrong, -wrong, correct, score_floor, margin_floor

    return ReviewPolicy(*max(product(scores, margins), key=utility))


def load_copilot(data: Path = DATA) -> tuple[SearchIndex, ReviewPolicy]:
    index = SearchIndex.load(data / "corpus.json")
    return index, fit_policy(index, load_cases(data / "calibration.json", index))
