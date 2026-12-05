"""Final evidence selection keeps one plain-language passage when it ranks near the top."""
from src.retrieval.selection import select_passages


def _p(cid, source):
    return (cid, f"text {cid}", {"source": source, "title": cid})


def test_plain_language_passage_takes_the_last_slot():
    ranked = [_p("a", "StatPearls"), _p("b", "StatPearls"), _p("c", "StatPearls"), _p("d", "MedlinePlus")]
    assert [c for c, _, _ in select_passages(ranked, 3)] == ["a", "b", "d"]


def test_unchanged_when_already_included_or_absent_or_too_far():
    with_one = [_p("a", "StatPearls"), _p("m", "MedlinePlus"), _p("c", "StatPearls"), _p("d", "MedlinePlus")]
    assert [c for c, _, _ in select_passages(with_one, 3)] == ["a", "m", "c"]
    none = [_p(x, "StatPearls") for x in "abcde"]
    assert [c for c, _, _ in select_passages(none, 3)] == ["a", "b", "c"]
    far = [_p(x, "StatPearls") for x in "abcdefgh"] + [_p("z", "MedlinePlus")]
    assert [c for c, _, _ in select_passages(far, 3)] == ["a", "b", "c"]


def test_paper_corpus_results_are_unaffected():
    # corpus/ has no MedlinePlus, so selection is plain top-k there.
    ranked = [_p(x, s) for x, s in zip("abcd", ["StatPearls", "OpenFDA", "StatPearls", "OpenFDA"])]
    assert select_passages(ranked, 3) == ranked[:3]
