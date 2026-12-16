import json
import shutil

import pytest
from httpx import ASGITransport, AsyncClient

from copilot import DATA, Answer, SearchIndex, cite
from copilot_api import create_app
from evaluate_reviewed_lookup import GroundTruth, evaluate, judge
from request_scope import requests_an_action
from reviewed_lookup import ReviewedLookup


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.mark.parametrize(
    "probe",
    json.loads((DATA / "request-scope-probes.json").read_text()),
    ids=lambda probe: probe["id"],
)
def test_action_and_information_scope_are_distinct(probe):
    assert requests_an_action(probe["query"]) is probe["requested_action"]


@pytest.mark.parametrize(
    "update",
    [
        {"revision": 2, "quote": "completed vehicle forms were stored in the white binder."},
        {"quote": "This active revision has an unapproved instruction."},
    ],
)
def test_catalog_rejects_stale_and_unverifiable_quotes(tmp_path, update):
    catalog = json.loads((DATA / "reviewed-answers.json").read_text())
    catalog[0].update(update)
    candidate = tmp_path / "reviewed-answers.json"
    candidate.write_text(json.dumps(catalog), encoding="utf-8")
    index = SearchIndex.load(DATA / "corpus.json")
    with pytest.raises(ValueError, match="must quote an active source revision"):
        ReviewedLookup(index, candidate, DATA / "review-calibration.json")


def test_a_real_quote_from_the_right_source_can_be_incomplete():
    index = SearchIndex.load(DATA / "corpus.json")
    passage = index.sources[("charging-history", 1)]
    label = GroundTruth(source_id="charging-history", required_phrases=("charger ID", "vehicle ID"))
    answer = Answer(
        status="answered",
        citation=cite(passage),
        evidence=passage.excerpt,
        answer_span="charger ID",
    )
    assert judge(index, label, answer) == "incomplete_quote"
    assert (
        judge(index, label, answer.model_copy(update={"answer_span": passage.excerpt})) == "correct"
    )
    assert (
        judge(index, label, answer.model_copy(update={"answer_span": "fabricated vehicle ID"}))
        == "ungrounded_quote"
    )


@pytest.mark.anyio
async def test_review_api_exposes_each_result_and_marks_mixed_requests_for_review(tmp_path):
    for name in (
        "corpus.json",
        "calibration.json",
        "reviewed-answers.json",
        "review-calibration.json",
    ):
        shutil.copyfile(DATA / name, tmp_path / name)
    app = create_app(tmp_path)
    async with (
        app.router.lifespan_context(app),
        AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client,
    ):
        response = await client.post(
            "/v1/review",
            json={
                "questions": [
                    "What does a vibration measurement row contain?",
                    "Which charger was used? When did asset M45 start charging today?",
                ]
            },
        )
        assert response.status_code == 200
        result = response.json()
        assert result["status"] == "review_required"
        answered, abstained = result["results"]
        assert answered["status"] == "answered"
        assert answered["citation"]["source_id"] == "vibration-history"
        citation = (await client.get(answered["citation"]["href"])).json()
        assert answered["answer_span"] in citation["excerpt"]
        assert abstained["reason"] == "compound_question"
        assert "citation" not in abstained and "evidence" not in abstained
        assert (await client.post("/v1/review", json={"questions": []})).status_code == 422
        assert (
            await client.post("/v1/review", json={"questions": ["Which report?"] * 6})
        ).status_code == 422

        write = "Open a Documentation Feedback ticket for this mistake now."
        single = await client.post("/v1/ask", json={"query": write})
        assert single.json() == {"status": "abstained", "reason": "action_requested"}
        batch = await client.post(
            "/v1/review",
            json={
                "questions": [
                    "What does a vibration measurement row contain?",
                    write,
                ]
            },
        )
        assert batch.json()["status"] == "review_required"
        assert batch.json()["results"][0]["status"] == "answered"
        declined = batch.json()["results"][1]
        assert declined["reason"] == "action_requested"
        assert "citation" not in declined


def test_heldout_report_counts_wrong_answers_and_requests():
    report = evaluate()
    for policy in report["results"].values():
        assert policy["requests"] == (
            policy["fully_supported_requests"] + policy["requests_with_unsupported_questions"]
        )
        assert policy["supported_questions"] + policy["unsupported_questions"] == sum(
            len(row["questions"]) for row in policy["cases"]
        )
        assert policy["fully_correct_requests"] <= policy["fully_supported_requests"]
        assert (
            policy["unsupported_requests_marked_complete"]
            <= policy["requests_incorrectly_marked_complete"]
        )
