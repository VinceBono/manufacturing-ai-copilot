"""Local HTTP interface for revisioned maintenance evidence lookup."""

import os
import threading
import time
from collections import defaultdict, deque
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict

from copilot import DATA, Answer, Query, SearchIndex, fit_policy, load_cases
from grounded_answer import Generator, decide_generated, load_generator
from request_scope import requests_an_action
from reviewed_lookup import ReviewedLookup, ReviewRequest, ReviewResult, review_questions

WEB = Path(__file__).resolve().parent / "web"
ASK_LIMIT_PER_MINUTE = int(os.getenv("COPILOT_ASK_LIMIT_PER_MINUTE", "30"))
# Applies to all clients together, so spoofed client addresses cannot multiply model calls.
GLOBAL_LIMIT_PER_MINUTE = int(os.getenv("COPILOT_GLOBAL_LIMIT_PER_MINUTE", "120"))


class RateLimiter:
    """Sliding one-minute window per client address.

    shortcut: in-process memory, so limits reset on restart and are per worker;
    move to a shared store (e.g. Redis) before running more than one worker.
    """

    def __init__(self, limit: int, window: float = 60.0):
        self.limit, self.window = limit, window
        self._calls: dict[str, deque[float]] = defaultdict(deque)

    SWEEP_AT = 1024

    def _prune(self, key: str, now: float) -> deque[float] | None:
        calls = self._calls.get(key)
        while calls and now - calls[0] >= self.window:
            calls.popleft()
        if calls is not None and not calls:
            del self._calls[key]
            return None
        return calls

    def has_room(self, key: str, now: float) -> bool:
        """Check without storing anything, so refused or unseen keys cost no memory."""
        calls = self._prune(key, now)
        return (len(calls) if calls else 0) < self.limit

    def record(self, key: str, now: float) -> None:
        if len(self._calls) >= self.SWEEP_AT:
            for stale in list(self._calls):
                self._prune(stale, now)
        self._calls[key].append(now)


def allow_all(checks: tuple[tuple[RateLimiter, str], ...], lock: threading.Lock) -> bool:
    """Admit a call only if every window has room, then count it in all of them.

    A refused call is counted nowhere, so one client over its own limit cannot
    use up the shared budget. The lock covers sync routes in FastAPI's threadpool.
    """
    now = time.monotonic()
    with lock:
        if not all(limiter.has_room(key, now) for limiter, key in checks):
            return False
        for limiter, key in checks:
            limiter.record(key, now)
        return True


class Lookup(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: Query


class Source(BaseModel):
    source_id: str
    revision: int
    title: str
    excerpt: str


def create_app(
    data: Path = DATA,
    *,
    model_directory: Path | None = None,
    review_encoder_directory: Path | None = None,
    generator: Generator | None = None,
    ask_limit_per_minute: int = ASK_LIMIT_PER_MINUTE,
    global_limit_per_minute: int = GLOBAL_LIMIT_PER_MINUTE,
) -> FastAPI:
    """Load an immutable index and a calibration policy for the app's lifetime."""

    @asynccontextmanager
    async def lifespan(service: FastAPI) -> AsyncIterator[None]:
        index = SearchIndex.load(data / "corpus.json")
        calibration = load_cases(data / "calibration.json", index)
        service.state.index = index
        service.state.policy = fit_policy(index, calibration)
        catalog = data / "reviewed-answers.json"
        review_calibration = data / "review-calibration.json"
        encoder = review_encoder_directory or os.getenv("COPILOT_REVIEW_ENCODER")
        service.state.reviewed = (
            ReviewedLookup(
                index,
                catalog,
                review_calibration,
                encoder_directory=Path(encoder) if encoder else None,
            )
            if catalog.exists() or review_calibration.exists() or encoder
            else None
        )
        service.state.reader = None
        provider = os.getenv("COPILOT_GENERATOR")
        service.state.generator = generator or (load_generator(provider) if provider else None)
        model_path = model_directory or os.getenv("COPILOT_READER_MODEL")
        if model_path:
            from extractive_qa import LocalReader, fit_reader_threshold

            reader = LocalReader(Path(model_path))
            service.state.reader = reader
            service.state.reader_threshold = fit_reader_threshold(index, reader, calibration)
        yield

    service = FastAPI(
        title="Manufacturing AI Copilot",
        version="1.0.0",
        description="Look up cited excerpts in a fictional maintenance library.",
        lifespan=lifespan,
    )
    service.mount("/assets", StaticFiles(directory=WEB), name="assets")
    limiter = RateLimiter(ask_limit_per_minute)
    overall = RateLimiter(global_limit_per_minute)
    rate_lock = threading.Lock()

    def check_rate(http: Request) -> None:
        client = http.client.host if http.client else "unknown"
        # Global first: a refusal there never touches the per-client table.
        if not allow_all(((overall, "all"), (limiter, client)), rate_lock):
            raise HTTPException(status_code=429, detail="Too many requests. Try again shortly.")

    @service.get("/", include_in_schema=False)
    def home() -> FileResponse:
        return FileResponse(WEB / "index.html")

    @service.exception_handler(RequestValidationError)
    async def invalid_lookup(_: Request, error: RequestValidationError) -> JSONResponse:
        errors = [{key: item[key] for key in ("loc", "msg", "type")} for item in error.errors()]
        return JSONResponse(status_code=422, content={"detail": errors})

    @service.get("/healthz")
    def health() -> dict[str, str | int]:
        index = service.state.index
        return {
            "provenance": "synthetic",
            "corpus_version": index.version,
            "corpus_sha256": index.digest,
            "active_passages": len(index.passages),
            "answer_mode": (
                f"generated:{service.state.generator.name}"
                if service.state.generator
                else "local_reader"
                if service.state.reader
                else "retrieval_gate"
            ),
        }

    @service.post("/v1/ask", response_model_exclude_none=True)
    def ask(request: Lookup, http: Request) -> Answer:
        check_rate(http)
        if requests_an_action(request.query):
            return Answer(status="abstained", reason="action_requested")
        hits = service.state.index.rank(request.query)
        if service.state.generator is not None:
            return decide_generated(request.query, hits, service.state.generator)
        reader = service.state.reader
        if reader is None:
            return service.state.policy.decide(hits)
        from extractive_qa import decide_extractive

        # Retrieval assigns authority to one source. The reader can abstain but does not change it.
        reading = reader.read(request.query, hits[:1])
        return decide_extractive(hits, reading, service.state.reader_threshold)

    @service.post("/v1/review", response_model_exclude_none=True)
    def review(request: ReviewRequest, http: Request) -> ReviewResult:
        check_rate(http)
        reviewed = service.state.reviewed
        if reviewed is None:
            raise HTTPException(status_code=503, detail="Reviewed evidence is unavailable.")
        return review_questions(request.questions, reviewed.decide)

    @service.get("/v1/sources/{source_id}/{revision}")
    def get_source(source_id: str, revision: int) -> Source:
        passage = service.state.index.sources.get((source_id, revision))
        if passage is None:
            raise HTTPException(status_code=404, detail="Source revision is unavailable.")
        return Source.model_validate(passage, from_attributes=True)

    return service


app = create_app()
