"""scripts/build_app_corpus.py: parsing each source and building a corpus offline."""
import csv
import io
import json
import pickle
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import build_app_corpus as bac  # noqa: E402

NXML = """<?xml version="1.0"?>
<book-part xmlns:xlink="http://www.w3.org/1999/xlink">
  <book-part-meta><title-group><title>Adult Dehydration</title></title-group></book-part-meta>
  <body>
    <sec><title>Continuing Education Activity</title><p>Earn credits for this activity.</p></sec>
    <sec><title>History and Physical</title>
      <p>Early signs include thirst, dark urine and reduced urine output.</p>
      <sec><title>Severe Dehydration</title><p>Confusion and low blood pressure suggest severe dehydration.</p></sec>
    </sec>
    <sec><title>Review Questions</title><p>Which of the following is correct?</p></sec>
  </body>
</book-part>"""

ARCHIVED_NXML = NXML.replace("Adult Dehydration", "Old Topic (Archived)")

MEDLINEPLUS = """<?xml version="1.0" encoding="UTF-8"?>
<health-topics total="2">
  <health-topic title="Dehydration" url="https://medlineplus.gov/dehydration.html" language="English">
    <also-called>Fluid loss</also-called>
    <full-summary>&lt;p&gt;Dehydration occurs when you use or lose more fluid than you take in.&lt;/p&gt;&lt;h3&gt;What are the symptoms of dehydration?&lt;/h3&gt;&lt;p&gt;In adults, the symptoms include:&lt;/p&gt;&lt;ul&gt;&lt;li&gt;Feeling very thirsty&lt;/li&gt;&lt;li&gt;Dark urine&lt;/li&gt;&lt;/ul&gt;</full-summary>
  </health-topic>
  <health-topic title="Deshidratación" url="https://medlineplus.gov/spanish/x.html" language="Spanish">
    <full-summary>&lt;p&gt;Texto.&lt;/p&gt;</full-summary>
  </health-topic>
</health-topics>"""

COMBO = {"openfda": {"generic_name": ["SITAGLIPTIN AND METFORMIN HYDROCHLORIDE"],
                     "substance_name": ["SITAGLIPTIN", "METFORMIN HYDROCHLORIDE"],
                     "product_type": ["HUMAN PRESCRIPTION DRUG"]},
         "indications_and_usage": ["ZITUVIMET is a combination of sitagliptin and metformin."],
         "effective_time": "20240101"}
SINGLE = {"openfda": {"generic_name": ["METFORMIN HYDROCHLORIDE"], "substance_name": ["METFORMIN HYDROCHLORIDE"],
                     "product_type": ["HUMAN PRESCRIPTION DRUG"]},
          "indications_and_usage": ["Metformin is indicated as an adjunct to diet and exercise in type 2 diabetes."],
          "contraindications": ["Severe renal impairment (eGFR below 30 mL/min/1.73 m2)."],
          "drug_interactions": ["Carbonic anhydrase inhibitors may increase the risk of lactic acidosis."],
          "boxed_warning": ["WARNING: LACTIC ACIDOSIS. Postmarketing cases of metformin-associated lactic acidosis."],
          "effective_time": "20230101"}


def _base_corpus(path: Path) -> None:
    path.mkdir(parents=True)
    with open(path / "full_corpus_chunks.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=bac.FIELDS)
        w.writeheader()
        w.writerow({"chunk_id": "StatPearls_0_0", "source": "StatPearls", "title": "Asthma -- Treatment",
                    "field": "clinical_guideline", "text": "Asthma -- Treatment. Inhaled corticosteroids."})
        w.writerow({"chunk_id": "StatPearls_1_0", "source": "StatPearls",
                    "title": "Diaphragm Trauma(Archived) -- Evaluation", "field": "clinical_guideline",
                    "text": "Outdated text."})
        w.writerow({"chunk_id": "OpenFDA_0_0", "source": "OpenFDA", "title": "metformin",
                    "field": "indications", "text": "ZITUVIMET is a combination of sitagliptin and metformin."})
        w.writerow({"chunk_id": "OpenFDA_2_0", "source": "OpenFDA", "title": "insulin",
                    "field": "indications", "text": "Old generic insulin passage."})
        w.writerow({"chunk_id": "OpenFDA_1_0", "source": "OpenFDA", "title": "lisinopril",
                    "field": "indications", "text": "Lisinopril is indicated for hypertension."})


def _raw(out: Path) -> None:
    raw = out / "raw"
    (raw / "openfda").mkdir(parents=True)
    with tarfile.open(raw / "statpearls_NBK430685.tar.gz", "w:gz") as tar:
        for name, body in (("statpearls/NBK1.nxml", NXML), ("statpearls/NBK2.nxml", ARCHIVED_NXML)):
            data = body.encode()
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    (raw / "medlineplus_topics.xml").write_text(MEDLINEPLUS, encoding="utf-8")
    (raw / "openfda" / "metformin.json").write_text(json.dumps({"results": [COMBO, SINGLE]}), encoding="utf-8")
    glargine = {"openfda": {"generic_name": ["INSULIN GLARGINE"], "substance_name": ["INSULIN GLARGINE"],
                            "product_type": ["HUMAN PRESCRIPTION DRUG"]},
                "indications_and_usage": ["Insulin glargine is a long-acting human insulin analog."]}
    (raw / "openfda" / "insulin_glargine.json").write_text(json.dumps({"results": [glargine]}), encoding="utf-8")


def _read(out: Path) -> list[dict]:
    with open(out / "full_corpus_chunks.csv", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture()
def built(tmp_path, monkeypatch):
    base, out = tmp_path / "corpus", tmp_path / "corpus_app"
    _base_corpus(base)
    _raw(out)
    monkeypatch.setattr(bac, "DRUGS", ["metformin", "warfarin", "insulin glargine"])  # not cached: skipped offline
    assert bac.main(["--out", str(out), "--base", str(base), "--offline"]) == 0
    return out


def test_chunker_keeps_sentences_and_sizes():
    text = " ".join(f"Sentence number {i} explains one thing about dehydration." for i in range(60))
    chunks = bac.chunk_text(text)
    assert len(chunks) > 3
    assert all(len(c) <= bac.HARD_MAX_CHARS for c in chunks)
    assert all(c.endswith(".") for c in chunks)
    assert " ".join(chunks) == bac.clean(text)


def test_statpearls_sections_and_skips():
    title, sections = bac.parse_statpearls_article(NXML.encode())
    assert title == "Adult Dehydration"
    names = [name for name, _ in sections]
    assert names == ["History and Physical", "History and Physical -- Severe Dehydration"]


def test_single_ingredient_label_is_chosen_over_combination():
    assert bac.pick_single_ingredient_label([COMBO, SINGLE], "metformin") is SINGLE
    assert bac.pick_single_ingredient_label([COMBO], "metformin") is None


def test_medlineplus_link_is_the_latest():
    page = ('<a href="https://medlineplus.gov/xml/mplus_topics_2026-11-20.xml">x</a>'
            '<a href="xml/mplus_topics_2026-12-01.xml">y</a>')
    assert bac.latest_medlineplus_url(page) == "https://medlineplus.gov/xml/mplus_topics_2026-12-01.xml"


def test_offline_build_combines_sources(built):
    rows = _read(built)
    by_source = {}
    for r in rows:
        by_source.setdefault(r["source"], []).append(r)
    # StatPearls comes from the full file; corpus/ StatPearls rows and archived articles are gone.
    titles = {r["title"] for r in by_source["StatPearls"]}
    assert titles == {"Adult Dehydration -- History and Physical",
                      "Adult Dehydration -- History and Physical -- Severe Dehydration"}
    assert not any("Archived" in r["title"] or "Continuing Education" in r["text"] for r in rows)
    # MedlinePlus: English only, HTML stripped, alias in the passage text.
    intro, symptoms = by_source["MedlinePlus"]
    assert intro["title"] == "Dehydration -- Summary" and "Fluid loss" in intro["text"]
    # Each question heading stays with its own content.
    assert symptoms["title"] == "Dehydration -- What are the symptoms of dehydration?"
    assert "In adults, the symptoms include: Feeling very thirsty. Dark urine" in symptoms["text"]
    assert "<" not in symptoms["text"]
    # openFDA: the combination label is replaced by the single-ingredient one with the new sections;
    # lisinopril (not re-fetched) keeps its corpus/ passage.
    fda = {(r["title"], r["field"]) for r in by_source["OpenFDA"]}
    assert ("metformin", "drug_interactions") in fda and ("metformin", "boxed_warning") in fda
    assert ("lisinopril", "indications") in fda
    assert not any("ZITUVIMET" in r["text"] for r in rows)
    # The specific insulin label replaces corpus/'s generic "insulin" passages.
    assert ("insulin glargine", "indications") in fda
    assert not any(r["title"] == "insulin" for r in rows)
    assert len({r["chunk_id"] for r in rows}) == len(rows)


def test_bm25_index_matches_the_corpus(built):
    with open(built / "bm25_index.pkl", "rb") as f:
        bm25 = pickle.load(f)["bm25"]
    rows = _read(built)
    assert bm25.corpus_size == len(rows)
    tokenize = bac.biomedical_tokenizer()
    scores = bm25.get_scores(tokenize("metformin lactic acidosis interaction"))
    best = rows[int(scores.argmax())]
    assert best["title"] == "metformin"
    manifest = json.loads((built / "manifest.json").read_text())
    assert manifest["total"] == len(rows) and "MedlinePlus" in manifest["passages"]


def test_refuses_to_overwrite_the_paper_corpus(tmp_path):
    with pytest.raises(SystemExit):
        bac.main(["--out", str(tmp_path), "--base", str(tmp_path), "--offline"])


def test_interrupted_download_resumes_from_the_partial_file(tmp_path):
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    payload = bytes(range(256)) * 4000  # ~1 MB
    seen_ranges = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            rng = self.headers.get("Range")
            seen_ranges.append(rng)
            start = int(rng.split("=")[1].rstrip("-")) if rng else 0
            body = payload[start:]
            self.send_response(206 if rng else 200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        dest = tmp_path / "big.tar.gz"
        (tmp_path / "big.tar.gz.part").write_bytes(payload[:300000])  # left by an interrupted run
        bac.fetch(f"http://127.0.0.1:{server.server_port}/big.tar.gz", dest)
        assert dest.read_bytes() == payload
        assert seen_ranges == ["bytes=300000-"]
        assert not (tmp_path / "big.tar.gz.part").exists()
    finally:
        server.shutdown()


def test_html_headings_do_not_get_doubled_punctuation():
    text = bac.strip_tags("<h3>What is dehydration?</h3><p>It is fluid loss.</p><ul><li>Thirst</li></ul>")
    assert "?." not in text and ".." not in text
    assert text.startswith("What is dehydration? It is fluid loss.")


IBU_OTC = {"openfda": {"generic_name": ["IBUPROFEN"], "substance_name": ["IBUPROFEN"], "product_type": ["HUMAN OTC DRUG"]},
           "purpose": ["Pain reliever"], "ask_doctor": ["Ask a doctor before use if you have high blood pressure."],
           "warnings": ["Stomach bleeding warning."], "stop_use": ["Stop use if you vomit blood."],
           "when_using": ["Take with food."], "do_not_use": ["Right before or after heart surgery."],
           "effective_time": "20250101"}
IBU_RX = {"openfda": {"generic_name": ["IBUPROFEN"], "substance_name": ["IBUPROFEN"],
                      "product_type": ["HUMAN PRESCRIPTION DRUG"]},
          "drug_interactions": ["ACE inhibitors and ARBs: NSAIDs may diminish the antihypertensive effect."],
          "effective_time": "20240101"}


def test_prescription_and_otc_labels_are_both_kept():
    picks = bac.pick_labels([IBU_OTC, IBU_RX], ["IBUPROFEN"])
    assert [kind for kind, _ in picks] == ["prescription label", "over-the-counter label"]
    rows = [r for kind, label in picks for r in bac.openfda_rows(label, "ibuprofen", kind)]
    assert any("(prescription label) -- drug interactions" in r["text"] and "ARBs" in r["text"] for r in rows)
    assert any("(over-the-counter label)" in r["text"] for r in rows)


def test_combination_product_is_found_by_all_its_ingredients():
    hyd_apap = {"openfda": {"generic_name": ["HYDROCODONE BITARTRATE AND ACETAMINOPHEN"],
                            "substance_name": ["HYDROCODONE BITARTRATE", "ACETAMINOPHEN"],
                            "product_type": ["HUMAN PRESCRIPTION DRUG"]},
                "boxed_warning": ["Addiction, abuse, and misuse; hepatotoxicity."]}
    assert bac.pick_labels([hyd_apap], ["HYDROCODONE"]) == []
    assert bac.pick_labels([hyd_apap], ["HYDROCODONE", "ACETAMINOPHEN"])[0][1] is hyd_apap
    assert bac.pick_labels([hyd_apap], ["ACETAMINOPHEN", "OXYCODONE"]) == []
