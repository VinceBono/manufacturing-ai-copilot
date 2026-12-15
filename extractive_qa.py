"""Optional local span extraction over retrieved evidence."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from copilot import WRONG_ANSWER_COST, Answer, Hit, LabeledQuery, SearchIndex, cite

MODEL_ID = "deepset/minilm-uncased-squad2"
MODEL_REVISION = "934656cdda79824eabf503ed56e15c01ddbdbe3f"
REFERENCE_WEIGHTS_SHA256 = "240478c7251d5e55be35feb47177054b960259b9328af662ea3cee87ce9755a6"


@dataclass(frozen=True)
class Span:
    text: str
    support: float


@dataclass(frozen=True)
class Reading:
    hit: Hit
    span: Span


def best_span(
    text: str,
    start_logits: np.ndarray,
    end_logits: np.ndarray,
    offsets: list[tuple[int, int]],
    passage_tokens: list[int],
    null_index: int,
    *,
    max_tokens: int = 30,
) -> Span | None:
    """Return the highest-scoring valid passage span relative to the null score."""
    if not passage_tokens:
        return None
    indices = np.asarray(passage_tokens)
    scores = start_logits[indices, None] + end_logits[indices][None, :]
    widths = indices[None, :] - indices[:, None]
    scores[(widths < 0) | (widths >= max_tokens)] = -np.inf
    row, col = np.unravel_index(np.argmax(scores), scores.shape)
    beginning, ending = offsets[indices[row]][0], offsets[indices[col]][1]
    null_score = start_logits[null_index] + end_logits[null_index]
    if not np.isfinite(scores[row, col]) or not np.isfinite(null_score):
        return None
    return Span(text[beginning:ending], float(scores[row, col] - null_score))


class LocalReader:
    """Read a trusted local Safetensors checkpoint on CPU."""

    def __init__(self, directory: Path):
        import torch
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        torch.set_num_threads(2)
        self._torch = torch
        with (directory / "model.safetensors").open("rb") as handle:
            self.weights_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
        self.tokenizer = AutoTokenizer.from_pretrained(
            directory, local_files_only=True, trust_remote_code=False, use_fast=True
        )
        self.model = AutoModelForQuestionAnswering.from_pretrained(
            directory, local_files_only=True, trust_remote_code=False, use_safetensors=True
        ).eval()

    def read(self, query: str, candidates: tuple[Hit, ...]) -> Reading | None:
        """Score spans on the passages supplied by the retrieval policy."""
        if not candidates:
            return None
        # Reserve tokens for the evidence so an unusually token-dense question
        # can fall back to related sources instead of failing pair tokenization.
        if len(self.tokenizer(query, add_special_tokens=False)["input_ids"]) > 128:
            return None
        encoded = self.tokenizer(
            [query] * len(candidates),
            [hit.passage.excerpt for hit in candidates],
            max_length=384,
            truncation="only_second",
            padding=True,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        sequences = [encoded.sequence_ids(i) for i in range(len(candidates))]
        offsets = encoded.pop("offset_mapping").tolist()
        with self._torch.inference_mode():
            output = self.model(**encoded)
        starts = output.start_logits.float().numpy()
        ends = output.end_logits.float().numpy()
        readings = []
        for i, hit in enumerate(candidates):
            passage_tokens = [token for token, owner in enumerate(sequences[i]) if owner == 1]
            null_index = encoded["input_ids"][i].tolist().index(self.tokenizer.cls_token_id)
            span = best_span(
                hit.passage.excerpt, starts[i], ends[i], offsets[i], passage_tokens, null_index
            )
            if span and span.text:
                readings.append(Reading(hit, span))
        return max(readings, key=lambda reading: reading.span.support, default=None)


def decide_extractive(hits: tuple[Hit, ...], reading: Reading | None, threshold: float) -> Answer:
    """Quote a verified substring and its full revisioned context."""
    if not hits:
        return Answer(status="abstained", reason="no_match")
    if reading is None or reading.span.support < threshold:
        return Answer(
            status="abstained",
            reason="unsupported_span",
            related_sources=tuple(cite(hit.passage) for hit in hits[:3]),
        )
    passage = reading.hit.passage
    return Answer(
        status="answered",
        evidence=passage.excerpt,
        citation=cite(passage),
        answer_span=reading.span.text,
    )


def fit_reader_threshold(
    index: SearchIndex,
    reader: LocalReader,
    calibration: tuple[LabeledQuery, ...],
    *,
    candidate_count: int = 1,
) -> float:
    """Fit a single reader cutoff on calibration answers and misses."""
    observations = [
        (reading.span.support, reading.hit.passage.source_id == case.expected_source)
        for case in calibration
        if (reading := reader.read(case.query, index.rank(case.query)[:candidate_count]))
        is not None
    ]
    scores = {value for value, _ in observations}
    if not scores:
        raise ValueError("No candidate spans were found in the calibration set.")
    scores.add(float(np.nextafter(max(scores), np.inf)))

    def utility(threshold: float) -> tuple[int, int, int, float]:
        decisions = [correct for margin, correct in observations if margin >= threshold]
        correct = sum(decisions)
        wrong = len(decisions) - correct
        return correct - WRONG_ANSWER_COST * wrong, -wrong, correct, threshold

    return max(scores, key=utility)
