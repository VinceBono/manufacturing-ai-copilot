import numpy as np

from copilot import DATA, Hit, SearchIndex
from extractive_qa import Reading, Span, best_span, decide_extractive


def test_decoder_excludes_query_tokens_and_compares_to_null():
    offsets = [(0, 0), (0, 5), (0, 5), (6, 9), (10, 14), (0, 0)]
    start = np.array([4.0, 50.0, 3.0, 2.0, 0.0, 50.0])
    end = np.array([1.0, 50.0, 0.0, 3.0, 7.0, 50.0])
    predicted = best_span("asset and time", start, end, offsets, [2, 3, 4], 0, max_tokens=2)
    assert predicted == Span("and time", 4.0)


def test_reader_abstains_below_threshold_and_preserves_exact_source_revision():
    index = SearchIndex.load(DATA / "corpus.json")
    passage = index.sources["charging-history", 1]
    hit = Hit(passage, 0.5)
    weak = decide_extractive((hit,), Reading(hit, Span("charger ID", -4)), 2.0)
    assert weak.citation is None
    assert weak.reason == "unsupported_span"
    assert weak.related_sources[0].source_id == passage.source_id
    strong = decide_extractive((hit,), Reading(hit, Span("charger ID", 4)), 2.0)
    assert strong.answer_span in strong.evidence
    assert strong.citation.revision == passage.revision
