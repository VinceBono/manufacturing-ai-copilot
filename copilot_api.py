"""Local HTTP interface for revisioned maintenance evidence lookup."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict

from copilot import DATA, Answer, Query, load_copilot

WEB = Path(__file__).resolve().parent / "web"


class Lookup(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: Query


class Source(BaseModel):
    source_id: str
    revision: int
    title: str
    excerpt: str


def create_app(data: Path = DATA) -> FastAPI:
    """Load an immutable index and a calibration policy for the app's lifetime."""

    @asynccontextmanager
    async def lifespan(service: FastAPI) -> AsyncIterator[None]:
        service.state.index, service.state.policy = load_copilot(data)
        yield

    service = FastAPI(
        title="Manufacturing AI Copilot",
        version="1.0.0",
        description="Look up cited excerpts in a fictional maintenance library.",
        lifespan=lifespan,
    )
    service.mount("/assets", StaticFiles(directory=WEB), name="assets")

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
        }

    @service.post("/v1/ask", response_model_exclude_none=True)
    def ask(request: Lookup) -> Answer:
        return service.state.policy.decide(service.state.index.rank(request.query))

    @service.get("/v1/sources/{source_id}/{revision}")
    def get_source(source_id: str, revision: int) -> Source:
        passage = service.state.index.sources.get((source_id, revision))
        if passage is None:
            raise HTTPException(status_code=404, detail="Source revision is unavailable.")
        return Source.model_validate(passage, from_attributes=True)

    return service


app = create_app()
