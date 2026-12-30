from ragkit.data import build, sample
from ragkit.fusion import rrf
from ragkit.metrics import bootstrap_ci, reciprocal_rank, recall_at_k, summarise
from ragkit.retrievers import BM25, tokenize
import pytest


def test_recall_and_mrr():
    assert recall_at_k([3, 1, 2], 1, 1) == 0.0
    assert recall_at_k([3, 1, 2], 1, 2) == 1.0
    assert reciprocal_rank([3, 1, 2], 1) == 0.5
    assert reciprocal_rank([3, 2], 1) == 0.0


def test_summarise():
    m = summarise([([1, 2], 1), ([2, 1], 1)])
    assert m["recall@1"] == 0.5 and m["recall@5"] == 1.0 and m["mrr@10"] == 0.75


def test_rrf_prefers_documents_both_rankers_like():
    # doc 2 is in both lists (2nd and 1st); docs 1 and 3 appear in only one list
    assert rrf([[1, 2, 9], [2, 3, 8]])[0] == 2


def test_rrf_rewards_a_top_rank_over_two_middling_ones():
    # doc 1 is 1st and 3rd, doc 3 is 3rd and 1st, doc 2 is 2nd and 2nd.
    # Docs 1 and 3 tie (ordered by id) and both beat doc 2, because a top rank counts for more.
    assert rrf([[1, 2, 3], [3, 2, 1]]) == [1, 3, 2]


def test_rrf_is_deterministic_on_ties():
    assert rrf([[1, 2], [2, 1]]) == [1, 2]


def test_tokenize_drops_stopwords():
    assert tokenize("What is the capital of France?") == ["capital", "france"]


def test_tokenize_documents_current_unicode_fragments():
    assert tokenize("café Zürich 東京") == ["caf", "z", "rich"]


def test_bm25_finds_keyword_match():
    docs = ["cats purr softly", "the river flows to the sea", "stock markets fell sharply"]
    assert BM25(docs).search("sea river", k=1) == [1]


def test_bm25_searches_accented_unicode_query_with_current_tokenization():
    docs = ["Paris museum", "Café Zürich landmarks", "Café Paris", "Basel tourism"]
    assert BM25(docs).search("café Zürich", k=1) == [1]


def test_build_and_sample_are_deterministic():
    raw = {"data": [{"paragraphs": [{"context": "p0", "qas": [{"question": "q0"}, {"question": "q1"}]},
                                    {"context": "p1", "qas": [{"question": "q2"}]}]}]}
    paras, qs = build(raw)
    assert paras == ["p0", "p1"] and qs == [("q0", 0), ("q1", 0), ("q2", 1)]
    assert sample(qs, 2, seed=1) == sample(qs, 2, seed=1)


def test_bootstrap_ci_brackets_the_mean():
    lo, hi = bootstrap_ci([1.0] * 50 + [0.0] * 50)
    assert lo < 0.5 < hi


def test_repeated_documents_cannot_buy_extra_fusion_votes():
    assert rrf([[1, 1, 1, 2], [2, 3]]) == rrf([[1, 2], [2, 3]])
    assert rrf([[1, 1, 1, 2], [2, 3]])[0] == 2


@pytest.mark.parametrize("k", [-1, 0, True, 1.5])
def test_invalid_metric_cutoffs_are_rejected(k):
    for metric in (recall_at_k, reciprocal_rank):
        with pytest.raises(ValueError, match="positive"):
            metric([1, 2, 3], 2, k)


def test_empty_evaluation_cannot_emit_a_misleading_report():
    with pytest.raises(ValueError):
        summarise([])
    with pytest.raises(ValueError):
        sample([], 10)
    with pytest.raises(ValueError):
        sample([("q", 0)], 0)
    with pytest.raises(ValueError):
        bootstrap_ci([])
    with pytest.raises(ValueError):
        bootstrap_ci([float("nan")])


def test_cli_rejects_empty_evaluation_before_loading_data(monkeypatch):
    from ragkit import evaluate
    monkeypatch.setattr("sys.argv", ["evaluate", "--n", "0"])
    monkeypatch.setattr(evaluate.data, "load", lambda: pytest.fail("must validate before downloading data"))
    with pytest.raises(SystemExit) as exc:
        evaluate.main()
    assert exc.value.code == 2


def test_tokenize_drops_stop_words_and_punctuation():
    assert tokenize("") == []
    assert tokenize("The of and!") == []
    assert tokenize("Who wrote Hamlet?") == ["wrote", "hamlet"]


def test_build_on_an_empty_dataset_returns_nothing():
    assert build({"data": []}) == ([], [])
    assert build({"data": [{"paragraphs": [{"context": "text", "qas": []}]}]}) == (["text"], [])


def test_bm25_rejects_an_empty_or_all_stop_word_corpus():
    with pytest.raises(ValueError, match="searchable word"):
        BM25([])
    with pytest.raises(ValueError, match="searchable word"):
        BM25(["the of and", ""])


def test_bm25_query_with_no_match_returns_documents_in_id_order():
    index = BM25(["alpha beta", "gamma delta"])
    assert index.search("zzzz", k=5) == [0, 1]
    assert index.search("", k=1) == [0]


@pytest.mark.parametrize("query", ["?!", "😀🚀", "東京"])
def test_bm25_returns_no_results_for_queries_without_searchable_tokens(query):
    index = BM25(["alpha beta", "gamma delta"])
    assert index.search(query, k=2) == []
