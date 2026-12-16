"""Local frozen MiniLM matches reviewed quotes and example questions by similarity."""

from pathlib import Path
from threading import Lock

import numpy as np

from copilot import Corpus, Hit
from fetch_reader import checksum

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MAX_TOKENS = 128
FILES = {
    "config.json": "953f9c0d463486b10a6871cc2fd59f223b2c70184f49815e7efbcab5d8908b41",
    "tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    "tokenizer_config.json": "acb92769e8195aabd29b7b2137a9e6d6e25c476a4f15aa4355c233426c61576b",
    "special_tokens_map.json": "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    "model.safetensors": "53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db",
}


class SemanticAnswerIndex:
    def __init__(self, corpus: Corpus, directory: Path):
        for filename, expected in FILES.items():
            if checksum(directory / filename) != expected:
                raise ValueError(f"Reviewed encoder checksum mismatch for {filename}.")

        import torch
        from transformers import AutoModel, AutoTokenizer

        torch.set_num_threads(2)
        self._torch = torch
        self._tokenizer_lock = Lock()
        options = {"local_files_only": True, "trust_remote_code": False}
        self._tokenizer = AutoTokenizer.from_pretrained(directory, **options)
        self._model = AutoModel.from_pretrained(directory, use_safetensors=True, **options).eval()
        self._passages = tuple(sorted(corpus.passages, key=lambda passage: passage.source_id))
        example_questions = [q for passage in self._passages for q in passage.example_questions]
        quotations = [passage.excerpt for passage in self._passages]
        vectors = self._encode(example_questions + quotations)
        self._examples = vectors[: len(example_questions)]
        self._quotes = vectors[len(example_questions) :]
        self._offsets = np.cumsum([0, *(len(p.example_questions) for p in self._passages)])[:-1]

    def _encode(self, texts: list[str]) -> np.ndarray:
        chunks = []
        with self._torch.inference_mode():
            for start in range(0, len(texts), 32):
                with self._tokenizer_lock:
                    inputs = self._tokenizer(
                        texts[start : start + 32],
                        padding=True,
                        truncation=True,
                        max_length=MAX_TOKENS,
                        return_tensors="pt",
                    )
                hidden = self._model(**inputs).last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                chunks.append(self._torch.nn.functional.normalize(pooled, p=2, dim=1).numpy())
        return np.concatenate(chunks)

    def rank(self, query: str) -> tuple[Hit, ...]:
        with self._tokenizer_lock:
            token_count = len(self._tokenizer(query)["input_ids"])
        if token_count > MAX_TOKENS:
            return ()
        vector = self._encode([query])[0]
        best_examples = np.maximum.reduceat(self._examples @ vector, self._offsets)
        scores = np.clip(0.5 * best_examples + 0.5 * (self._quotes @ vector), 0, 1)
        return tuple(
            Hit(self._passages[index], float(scores[index]))
            for index in np.argsort(-scores, kind="stable")
            if scores[index] > 0
        )
