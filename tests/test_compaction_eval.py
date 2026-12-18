"""Mock-only tests for the compaction-eval harness behind notebooks 32 and 33."""

import pytest

from aimu.tools import builtin

import compaction_eval as ce

R21 = "https://en.wikipedia.org/wiki/R21/Matrix-M"
RTSS = "https://en.wikipedia.org/wiki/RTS,S"
BEDNET = "https://en.wikipedia.org/wiki/Mosquito_net"

PAGES = {
    R21: "# R21/Matrix-M\n\nR21/Matrix-M is a malaria vaccine.\n\nIn a phase III trial its efficacy was 75 percent.",
    RTSS: "# RTS,S\n\nRTS,S is a malaria vaccine developed by GSK.\n\nIts efficacy over four doses was 36 percent.",
    BEDNET: "# Mosquito net\n\nA mosquito net protects sleepers from biting insects.",
}


def _fake_fetch(url):
    for key, text in PAGES.items():
        if ce.normalize_url(url) == key:
            return text
    raise builtin._FetchRefused(f"Error fetching page: 404 Client Error: Not Found for url: {url}")


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    monkeypatch.setattr(builtin, "_fetch_document", _fake_fetch)
    ce.build_corpus(list(PAGES), tmp_path)
    monkeypatch.undo()
    return ce.load_corpus(tmp_path)


# --- Task 1: frozen web -------------------------------------------------------------------------


def test_normalize_url_folds_variants():
    for variant in [
        "http://en.wikipedia.org/wiki/R21/Matrix-M",
        "https://en.m.wikipedia.org/wiki/R21/Matrix-M",
        "https://en.wikipedia.org/wiki/R21/Matrix-M#Efficacy",
        "https://en.wikipedia.org/wiki/R21%2FMatrix-M",
        "https://en.wikipedia.org/wiki/R21/Matrix-M/",
        "https://EN.Wikipedia.org/wiki/R21/Matrix-M?useskin=vector",
    ]:
        assert ce.normalize_url(variant) == R21


def test_search_tool_ranks_by_bm25_and_matches_builtin_shape(corpus):
    search = ce.make_search_tool(corpus)
    assert search.__name__ == "web_search"
    out = search("R21 efficacy trial", num_results=2)
    assert out.startswith(f"1. R21/Matrix-M\n   {R21}\n   ")
    assert out.count("\n\n") == 1


def test_search_with_no_match_says_so(corpus):
    assert ce.make_search_tool(corpus)("zzzz qqqq") == "No results found."


def test_get_web_content_reads_snapshot(corpus):
    with ce.frozen_web(corpus):
        assert "75 percent" in builtin.get_web_content("https://en.m.wikipedia.org/wiki/R21/Matrix-M#x")


def test_unknown_url_reads_like_a_dead_link(corpus):
    with ce.frozen_web(corpus):
        out = builtin.get_web_content("https://example.org/nope")
    assert out.startswith("Error fetching page: 404")


def test_fetch_page_uses_snapshot(corpus, tmp_path):
    tools = {t.__name__: t for t in ce.web_tools(corpus, tmp_path / "pages")}
    assert set(tools) == {"web_search", "get_web_content", "fetch_page", "read_page", "find_in_page"}
    with ce.frozen_web(corpus):
        out = tools["fetch_page"](R21, "efficacy")
    assert "page-" in out and "75 percent" in out


def test_frozen_web_restores_real_fetch(corpus):
    real = builtin._fetch_document
    with ce.frozen_web(corpus):
        assert builtin._fetch_document is not real
    assert builtin._fetch_document is real


def test_load_corpus_round_trips(corpus):
    assert set(corpus) == set(PAGES)
    page = corpus[R21]
    assert page["title"] == "R21/Matrix-M"
    assert page["text"] == PAGES[R21]
    assert page["license"] == "CC BY-SA 4.0"
    assert page["retrieved"]


def test_build_corpus_skips_pages_already_present(corpus, tmp_path, monkeypatch):
    def refuse(url):
        raise AssertionError(f"fetched {url} again")

    monkeypatch.setattr(builtin, "_fetch_document", refuse)
    ce.build_corpus(list(PAGES), tmp_path)


def test_web_guidance_prefers_fetch_page():
    assert "prefer `fetch_page`" in ce.WEB_GUIDANCE
