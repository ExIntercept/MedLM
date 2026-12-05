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


def test_fusion_merges_a_passage_found_by_both_retrievers():
    from src.retrieval.selection import fuse

    dense = [("7", "fluids", {"source": "MedlinePlus"}), ("9", "rest", {"source": "StatPearls"})]
    sparse = [(9, "rest", {"source": "StatPearls"}), (7, "fluids", {"source": "MedlinePlus"}),
              (3, "salt", {"source": "OpenFDA"})]
    out = fuse([dense, sparse], lambda m: 1.0)
    assert [cid for cid, _, _ in out] == ["7", "9", "3"] or [cid for cid, _, _ in out] == ["9", "7", "3"]
    assert len({cid for cid, _, _ in out}) == 3  # no duplicates across int and str ids


def test_fusion_weights_and_limit():
    from src.retrieval.selection import fuse

    a = [("1", "x", {"source": "A"}), ("2", "y", {"source": "B"})]
    out = fuse([a], lambda m: 5.0 if m["source"] == "B" else 1.0, limit=1)
    assert [cid for cid, _, _ in out] == ["2"]


def test_index_script_recreates_an_empty_l2_collection():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    import index_chroma

    class Coll:
        def __init__(self, space, n=0):
            self.metadata, self.n = ({"hnsw:space": space} if space else None), n

        def count(self):
            return self.n

    class Client:
        def __init__(self):
            self.deleted = False

        def get_or_create_collection(self, name, metadata):
            return Coll(None)  # an old collection created without a distance (l2)

        def delete_collection(self, name):
            self.deleted = True

        def create_collection(self, name, metadata):
            return Coll(metadata["hnsw:space"])

    c = Client()
    coll = index_chroma.open_collection(c)
    assert c.deleted and coll.metadata["hnsw:space"] == "cosine"
