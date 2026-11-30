"""Offline tests: no LLM calls and no embedding model needed."""

import re

import pytest

from transit_docs_rag.answer import quote_in
from transit_docs_rag.evaluate import answer_correct, first_hit_rank, is_gold, load_gold
from transit_docs_rag.ingest import load_chunks, split_words
from transit_docs_rag.retrieve import Retriever, rrf

CHUNKS = load_chunks()
GOLD = load_gold()


# --- ingest ----------------------------------------------------------------

def test_split_words_overlaps_and_covers_everything():
    words = [f"w{i}" for i in range(450)]
    pieces = split_words(" ".join(words), size=200, overlap=40)
    assert pieces[0].split()[-40:] == pieces[1].split()[:40]
    assert set(" ".join(pieces).split()) == set(words)


def test_chunk_ids_unique_and_cite_a_location():
    ids = [c["id"] for c in CHUNKS]
    assert len(ids) == len(set(ids))
    assert all(c["location"] and c["url"].startswith("https://") for c in CHUNKS)


# --- gold set --------------------------------------------------------------

@pytest.mark.parametrize("item", [g for g in GOLD if "sources" in g], ids=lambda g: g["id"])
def test_gold_sources_exist(item):
    assert any(is_gold(c["id"], item["sources"]) for c in CHUNKS)


def test_gold_patterns_compile_and_ids_unique():
    assert len({g["id"] for g in GOLD}) == len(GOLD)
    for g in GOLD:
        for p in g.get("must", []):
            re.compile(p)
        assert ("must" in g) != (g.get("answerable", True) is False)


# --- retrieval -------------------------------------------------------------

def test_rrf_rewards_agreement():
    # 2 is second in both lists; 0 and 1 are first in one list and absent from the other.
    assert rrf([[0, 2, 5], [1, 2, 6]])[0] == 2


def test_bm25_finds_exact_dollar_figure():
    top = Retriever(CHUNKS).search("credits of $395,925", k=3, method="bm25")
    assert any(c["doc"] == "nys_audit_2015s17_contract" for c in top)


def test_first_hit_rank():
    assert first_hit_rank(["a:p1:0", "b:p2:0"], ["b:p2"]) == 2
    assert first_hit_rank(["a:p1:0"], ["b:p2"]) is None
    assert not is_gold("b:p20:0", ["b:p2"])  # p2 must not match p20


# --- grounding and scoring --------------------------------------------------

def test_quote_check_ignores_case_punctuation_and_curly_quotes():
    text = "AAR fares are the same as the full fare on public transit."
    assert quote_in("AAR fares are the same as the FULL fare", text)
    assert quote_in("the full fare on “public” transit", text)
    assert not quote_in("AAR fares are half the full fare", text)
    assert not quote_in("", text)


def test_answer_correct():
    item = {"must": ["30", "7"]}
    assert answer_correct(item, True, "If you cancel 30% or miss more than 7 trips")
    assert not answer_correct(item, True, "If you cancel 30%")
    assert not answer_correct(item, False, "30 7")
    assert answer_correct({"answerable": False}, False, "Not in the documents.")
    assert not answer_correct({"answerable": False}, True, "It is 90%.")
