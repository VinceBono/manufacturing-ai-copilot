import json
import shutil

import pytest
from httpx import ASGITransport, AsyncClient

from copilot import DATA, Hit, ReviewPolicy, SearchIndex
from copilot_api import create_app
from evaluate_copilot import evaluate


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def index():
    return SearchIndex.load(DATA / "corpus.json")


def test_policy_distinguishes_low_score_close_matches_and_supported_evidence(index):
    first, second = index.passages[:2]
    policy = ReviewPolicy(0.2, 0.1)
    assert policy.decide(()).reason == "no_match"
    uncertain = policy.decide((Hit(first, 0.19),))
    assert uncertain.reason == "low_score"
    assert uncertain.evidence is None
    assert [source.source_id for source in uncertain.related_sources] == [first.source_id]
    assert policy.decide((Hit(first, 0.6), Hit(second, 0.56))).reason == "close_matches"
    answer = policy.decide((Hit(first, 0.6), Hit(second, 0.4)))
    assert answer.evidence == first.excerpt
    assert answer.citation.source_id == first.source_id
    assert answer.citation.revision == first.revision


def test_index_excludes_retired_revisions_and_is_deterministic(index):
    query = "where can I find a vehicle inspection from a previous shift"
    hits = index.rank(query)
    assert hits == index.rank(query)
    assert hits
    assert all(hit.passage.active for hit in hits)
    assert ("completed-checks", 2) not in index.sources
    assert ("completed-checks", 3) in index.sources


def test_benchmark_accounts_for_answers_and_abstentions():
    report = evaluate()
    assert report["calibration_cases"] > 0
    for result in report["held_out"].values():
        assert result["answerable_queries"] + result["unsupported_queries"] == report["test_cases"]
        assert result["answered_queries"] == (
            result["correctly_answered"]
            + result["wrong_source_on_answerable"]
            + result["unsupported_answered"]
        )
        assert 0 <= result["retrieval_recall_at_3"] <= 1


def test_benchmark_rejects_a_calibration_query_reused_in_test(tmp_path):
    for filename in ("corpus.json", "calibration.json"):
        shutil.copyfile(DATA / filename, tmp_path / filename)
    calibration = json.loads((DATA / "calibration.json").read_text(encoding="utf-8"))
    test = json.loads((DATA / "test.json").read_text(encoding="utf-8"))
    test[0]["query"] = calibration[0]["query"]
    (tmp_path / "test.json").write_text(json.dumps(test), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate query text"):
        evaluate(tmp_path)


@pytest.mark.anyio
async def test_api_resolves_exact_evidence_and_operates_without_the_test_set(tmp_path):
    for filename in ("corpus.json", "calibration.json"):
        shutil.copyfile(DATA / filename, tmp_path / filename)
    app = create_app(tmp_path)
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client,
    ):
        answer = await client.post(
            "/v1/ask", json={"query": "How do I locate a previous battery charging session?"}
        )
        assert answer.status_code == 200
        result = answer.json()
        assert result["status"] == "answered"
        assert result["citation"]["source_id"] == "charging-history"
        citation = await client.get(result["citation"]["href"])
        assert citation.status_code == 200
        assert result["evidence"] == citation.json()["excerpt"]
        assert (await client.get("/v1/sources/completed-checks/2")).status_code == 404
        assert (await client.get("/healthz")).json()["provenance"] == "synthetic"

        unsupported = await client.post("/v1/ask", json={"query": "zxqqzz mjxxpp"})
        assert unsupported.json() == {"status": "abstained", "reason": "no_match"}


@pytest.mark.anyio
@pytest.mark.parametrize(
    "body",
    [{"query": "  "}, {"query": "q" * 513}, {"query": 7}, {"query": "log", "token": "example"}],
)
async def test_api_rejects_invalid_queries_without_echoing_them(body):
    app = create_app()
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client,
    ):
        response = await client.post("/v1/ask", json=body)
    assert response.status_code == 422
    assert all("input" not in item for item in response.json()["detail"])
