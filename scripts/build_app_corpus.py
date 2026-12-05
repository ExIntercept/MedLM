"""Collect a larger retrieval corpus for the app (writes corpus_app/, never corpus/).

The paper's results were produced with corpus/ and chroma_db/, which stay
untouched. This script builds a second corpus for the live app:

  1. StatPearls (NCBI Bookshelf bulk file, CC BY-NC-ND 4.0): every current
     article with its clinically useful sections, instead of the ~3 sampled
     passages per article in corpus/. Archived (outdated) articles are dropped.
  2. MedlinePlus health topics (U.S. National Library of Medicine, public
     domain): plain-language summaries that match how patient answers are
     written.
  3. openFDA drug labels (public domain) for ~230 commonly used medicines and
     common combination products: indications, dosage, contraindications,
     boxed warning, warnings, drug interactions, adverse reactions, special
     populations, and the OTC "ask a doctor / do not use" sections. The
     prescription and the over-the-counter label are both kept where a medicine
     has both. A label is only used under the name of exactly its active
     ingredients (corpus/ had a sitagliptin + metformin product as "metformin").

Usage (from the project root, with the project's virtual environment):

    .\\.venv\\Scripts\\python.exe scripts\\build_app_corpus.py
    .\\.venv\\Scripts\\python.exe scripts\\index_chroma.py     # optional dense index, slow on CPU

then in .env:

    CORPUS_DIR=corpus_app
    CHROMA_DB_DIR=chroma_db_app

Downloads are cached in corpus_app/raw/, so an interrupted run resumes. Use
--skip-statpearls / --skip-medlineplus / --skip-openfda to leave a source out
(the corresponding part of corpus/ is kept instead), and --offline to build
only from what is already cached.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import pickle
import re
import sys
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator, Optional

ROOT = Path(__file__).resolve().parent.parent

USER_AGENT = "MedLM-corpus-builder/1.0 (academic capstone project)"
CHUNK_CHARS = 700          # target passage length; corpus/ has a 493-character median
HARD_MAX_CHARS = 1100      # a single sentence longer than this is split on spaces
FIELDS = ["chunk_id", "source", "title", "field", "text"]

STATPEARLS_URL = "https://ftp.ncbi.nlm.nih.gov/pub/litarch/3d/12/statpearls_NBK430685.tar.gz"
MEDLINEPLUS_INDEX_URL = "https://medlineplus.gov/xml.html"
OPENFDA_URL = "https://api.fda.gov/drug/label.json"

# Sections that are not clinical content, or that pulled in off-topic evidence
# (team-process text, exam questions, reference lists).
STATPEARLS_SKIP_SECTIONS = {
    "continuing education activity", "review questions", "references", "disclosure",
    "enhancing healthcare team outcomes", "nursing, allied health, and interprofessional team interventions",
    "nursing, allied health, and interprofessional team monitoring", "questions",
}

# Commonly prescribed / commonly asked-about medicines (generic names as openFDA
# lists them). Single-ingredient labels only; combinations are skipped.
DRUGS = [
    # cardiovascular
    "amlodipine", "lisinopril", "losartan", "valsartan", "olmesartan", "irbesartan", "telmisartan",
    "enalapril", "ramipril", "benazepril", "hydrochlorothiazide", "chlorthalidone", "furosemide",
    "torsemide", "bumetanide", "spironolactone", "eplerenone", "metoprolol", "atenolol", "carvedilol",
    "propranolol", "bisoprolol", "nebivolol", "labetalol", "diltiazem", "verapamil", "nifedipine",
    "hydralazine", "clonidine", "isosorbide mononitrate", "nitroglycerin", "digoxin", "amiodarone",
    "sotalol", "flecainide", "atorvastatin", "rosuvastatin", "simvastatin", "pravastatin", "lovastatin",
    "ezetimibe", "fenofibrate", "gemfibrozil", "warfarin", "apixaban", "rivaroxaban", "dabigatran",
    "edoxaban", "clopidogrel", "ticagrelor", "prasugrel", "aspirin", "sacubitril", "ivabradine",
    # diabetes / endocrine
    "metformin", "glipizide", "glimepiride", "glyburide", "pioglitazone", "sitagliptin", "linagliptin",
    "empagliflozin", "dapagliflozin", "canagliflozin", "semaglutide", "liraglutide", "dulaglutide",
    "tirzepatide", "insulin glargine", "insulin lispro", "insulin aspart", "insulin detemir",
    "insulin degludec", "levothyroxine", "liothyronine", "methimazole", "propylthiouracil",
    "prednisone", "prednisolone", "methylprednisolone", "dexamethasone", "hydrocortisone",
    "alendronate", "risedronate", "estradiol", "medroxyprogesterone", "norethindrone", "testosterone",
    # pain / musculoskeletal
    "acetaminophen", "ibuprofen", "naproxen", "diclofenac", "meloxicam", "celecoxib", "indomethacin",
    "ketorolac", "tramadol", "oxycodone", "hydrocodone", "morphine", "codeine", "tapentadol",
    "buprenorphine", "methadone", "naloxone", "cyclobenzaprine", "methocarbamol", "tizanidine",
    "baclofen", "gabapentin", "pregabalin", "allopurinol", "febuxostat", "colchicine",
    "methotrexate", "hydroxychloroquine", "sumatriptan", "rizatriptan",
    # respiratory / allergy
    "albuterol", "levalbuterol", "budesonide", "fluticasone", "mometasone", "beclomethasone",
    "montelukast", "tiotropium", "ipratropium", "cetirizine", "loratadine", "fexofenadine",
    "diphenhydramine", "hydroxyzine", "promethazine", "pseudoephedrine", "guaifenesin",
    "dextromethorphan", "benzonatate",
    # infection
    "amoxicillin", "ampicillin", "penicillin", "cephalexin", "cefdinir", "cefuroxime", "ceftriaxone",
    "azithromycin", "clarithromycin", "doxycycline", "minocycline", "ciprofloxacin", "levofloxacin",
    "moxifloxacin", "sulfamethoxazole", "nitrofurantoin", "metronidazole", "clindamycin",
    "vancomycin", "linezolid", "fluconazole", "terbinafine", "nystatin", "acyclovir", "valacyclovir",
    "oseltamivir", "ivermectin",
    # gastrointestinal
    "omeprazole", "esomeprazole", "pantoprazole", "lansoprazole", "famotidine", "ondansetron",
    "metoclopramide", "loperamide", "bisacodyl", "docusate", "polyethylene glycol", "sucralfate",
    "mesalamine", "dicyclomine",
    # mental health / neurology
    "sertraline", "fluoxetine", "citalopram", "escitalopram", "paroxetine", "venlafaxine",
    "duloxetine", "bupropion", "mirtazapine", "trazodone", "amitriptyline", "nortriptyline",
    "buspirone", "alprazolam", "lorazepam", "clonazepam", "diazepam", "zolpidem", "quetiapine",
    "olanzapine", "risperidone", "aripiprazole", "haloperidol", "lithium", "lamotrigine",
    "levetiracetam", "valproic acid", "carbamazepine", "topiramate", "phenytoin",
    "methylphenidate", "amphetamine", "atomoxetine", "donepezil", "memantine", "carbidopa",
    "ropinirole", "pramipexole",
    # urology / other
    "tamsulosin", "finasteride", "oxybutynin", "sildenafil", "tadalafil", "potassium chloride",
    "folic acid", "ferrous sulfate", "cyanocobalamin", "vitamin d", "isotretinoin", "tretinoin",
    "epinephrine", "dopamine", "norepinephrine",
]

# openFDA field -> corpus field, in the order passages are written.
FDA_SECTIONS = [
    ("boxed_warning", "boxed_warning", 6000),
    ("indications_and_usage", "indications", 4000),
    ("purpose", "indications", 1000),
    ("dosage_and_administration", "dosage", 5000),
    ("contraindications", "contraindications", 4000),
    ("do_not_use", "contraindications", 2000),
    ("warnings_and_cautions", "warnings", 8000),
    ("warnings", "warnings", 6000),
    ("ask_doctor", "warnings", 2000),
    ("ask_doctor_or_pharmacist", "drug_interactions", 2000),
    ("stop_use", "warnings", 2000),
    ("when_using", "warnings", 2000),
    ("drug_interactions", "drug_interactions", 8000),
    ("adverse_reactions", "adverse_reactions", 5000),
    ("use_in_specific_populations", "specific_populations", 5000),
    ("pregnancy_or_breast_feeding", "specific_populations", 1500),
    ("overdosage", "overdosage", 3000),
]


# ── helpers ────────────────────────────────────────────────────────────────
def log(msg: str) -> None:
    print(msg, flush=True)


def fetch(url: str, dest: Optional[Path] = None, retries: int = 4, timeout: int = 120) -> bytes:
    """GET with retries. With ``dest`` the body is streamed to disk (via a .part file)."""
    last: Optional[Exception] = None
    for attempt in range(retries):
        try:
            headers = {"User-Agent": USER_AGENT}
            part = dest.with_suffix(dest.suffix + ".part") if dest is not None else None
            have = part.stat().st_size if part is not None and part.exists() else 0
            if have:
                headers["Range"] = f"bytes={have}-"  # continue an interrupted download
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if dest is None:
                    return resp.read()
                resumed = have and resp.status == 206
                if have and not resumed:
                    log("    the server can't resume; starting the download again")
                done = have if resumed else 0
                total = int(resp.headers.get("Content-Length") or 0) + done
                if resumed:
                    log(f"    resuming at {done / 1e6:,.0f} MB")
                last_report = 0.0
                with open(part, "ab" if resumed else "wb") as out:
                    while True:
                        block = resp.read(1 << 20)
                        if not block:
                            break
                        out.write(block)
                        done += len(block)
                        if time.time() - last_report > 5:
                            pct = f" ({100 * done / total:.0f}%)" if total else ""
                            log(f"    {done / 1e6:,.0f} MB{pct}")
                            last_report = time.time()
                part.replace(dest)
                return b""
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise
            last = exc
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last = exc
        time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"could not download {url}: {last}")


_WS = re.compile(r"\s+")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])")


def clean(text: str) -> str:
    return _WS.sub(" ", html.unescape(text or "")).strip()


def strip_tags(markup: str) -> str:
    text = re.sub(r"<(br|/p|/li|/h\d)\s*/?>", ". ", markup or "", flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = clean(text).replace(" .", ".")
    return re.sub(r"([.?!:])\.+", r"\1", text)  # "What is it?." -> "What is it?"


def chunk_text(text: str, target: int = CHUNK_CHARS, hard_max: int = HARD_MAX_CHARS) -> list[str]:
    """Split on sentence boundaries into passages of about ``target`` characters."""
    text = clean(text)
    if not text:
        return []
    pieces: list[str] = []
    for sent in _SENT.split(text):
        while len(sent) > hard_max:
            cut = sent.rfind(" ", 0, hard_max)
            cut = cut if cut > hard_max // 2 else hard_max
            pieces.append(sent[:cut])
            sent = sent[cut:].strip()
        if sent:
            pieces.append(sent)
    chunks, current = [], ""
    for piece in pieces:
        if current and len(current) + 1 + len(piece) > target:
            chunks.append(current)
            current = piece
        else:
            current = f"{current} {piece}".strip()
    if current:
        if chunks and len(current) < target // 4:
            chunks[-1] = f"{chunks[-1]} {current}"
        else:
            chunks.append(current)
    return chunks


def is_archived(title: str) -> bool:
    return "(archived)" in (title or "").lower()


# ── StatPearls ─────────────────────────────────────────────────────────────
def _text_of(el: ET.Element) -> str:
    return clean(" ".join(el.itertext()))


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_statpearls_article(xml_bytes: bytes) -> tuple[str, list[tuple[str, str]]]:
    """(article title, [(section path, text)]) from one StatPearls .nxml file."""
    root = ET.fromstring(xml_bytes)
    for el in root.iter():
        el.tag = _local(el.tag)
    title_el = None  # Elements without children are falsy, so no `or` chaining here.
    for path in (".//book-part-meta/title-group/title", ".//title-group/title", ".//title"):
        title_el = root.find(path)
        if title_el is not None:
            break
    title = _text_of(title_el) if title_el is not None else ""
    body = root.find(".//body")
    sections: list[tuple[str, str]] = []
    if body is None:
        return title, sections

    def walk(sec: ET.Element, path: list[str]) -> None:
        sec_title_el = sec.find("title")
        name = _text_of(sec_title_el) if sec_title_el is not None else ""
        here = path + ([name] if name else [])
        if name.lower() in STATPEARLS_SKIP_SECTIONS:
            return
        own = [_text_of(child) for child in sec if child.tag in ("p", "list", "disp-quote", "def-list")]
        own_text = " ".join(t for t in own if t)
        if own_text:
            sections.append((" -- ".join(here), own_text))
        for child in sec:
            if child.tag == "sec":
                walk(child, here)

    for sec in body.findall("sec"):
        walk(sec, [])
    return title, sections


def statpearls_rows(archive: Path, limit: Optional[int] = None) -> Iterator[dict]:
    articles = 0
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar:
            if not member.isfile() or not member.name.endswith(".nxml"):
                continue
            handle = tar.extractfile(member)
            if handle is None:
                continue
            try:
                title, sections = parse_statpearls_article(handle.read())
            except ET.ParseError:
                continue
            if not title or is_archived(title) or not sections:
                continue
            for sec_title, text in sections:
                full_title = f"{title} -- {sec_title}" if sec_title else title
                for piece in chunk_text(text):
                    yield {"source": "StatPearls", "title": full_title, "field": "clinical_guideline",
                           "text": f"{full_title}. {piece}"}
            articles += 1
            if articles % 1000 == 0:
                log(f"    {articles:,} StatPearls articles parsed")
            if limit and articles >= limit:
                break
    log(f"  StatPearls: {articles:,} current articles")


# ── MedlinePlus ────────────────────────────────────────────────────────────
def latest_medlineplus_url(index_html: str) -> str:
    links = re.findall(r'href="([^"]*mplus_topics_(\d{4}-\d{2}-\d{2})\.xml)"', index_html)
    if not links:
        raise RuntimeError("no mplus_topics_YYYY-MM-DD.xml link on the MedlinePlus XML page")
    href = max(links, key=lambda pair: pair[1])[0]
    return urllib.parse.urljoin(MEDLINEPLUS_INDEX_URL, href)


_HEADING = re.compile(r"<h[1-6][^>]*>(.*?)</h[1-6]>", re.I | re.S)


def medlineplus_sections(markup: str) -> list[tuple[str, str]]:
    """[(heading, text)] for a MedlinePlus summary. Summaries are written as
    question headings ("What are the symptoms of dehydration?"); keeping each
    heading with its content stops a symptom list being cut off from the
    question it answers. Text before the first heading has heading ""."""
    parts = _HEADING.split(markup)
    sections = []
    lead = strip_tags(parts[0])
    if lead:
        sections.append(("", lead))
    for i in range(1, len(parts) - 1, 2):
        heading, body = strip_tags(parts[i]), strip_tags(parts[i + 1])
        if body:
            sections.append((heading, body))
    return sections


def medlineplus_rows(xml_path: Path) -> Iterator[dict]:
    topics = 0
    for _, el in ET.iterparse(xml_path, events=("end",)):
        if _local(el.tag) != "health-topic":
            continue
        if el.get("language", "English") != "English":
            el.clear()
            continue
        title = clean(el.get("title", ""))
        summary_el = el.find("full-summary")
        markup = summary_el.text if summary_el is not None else ""
        also = [clean(a.text or "") for a in el.findall("also-called")]
        sections = medlineplus_sections(markup or "")
        if title and sections:
            label = f"{title} (also called: {', '.join(also)})" if also else title
            for heading, body in sections:
                section = heading or "Summary"
                for piece in chunk_text(body):
                    yield {"source": "MedlinePlus", "title": f"{title} -- {section}", "field": "patient_education",
                           "text": f"{label} -- {section} {piece}" if heading else f"{label} -- Summary. {piece}"}
            topics += 1
        el.clear()
    log(f"  MedlinePlus: {topics:,} English health topics")


# ── openFDA ────────────────────────────────────────────────────────────────
def _sections_present(label: dict) -> int:
    return sum(1 for key, _, _ in FDA_SECTIONS if label.get(key))


# Prescription and over-the-counter labels say different things: the
# prescription ibuprofen label lists interactions with blood pressure medicines,
# the OTC one says "ask a doctor if you have high blood pressure". Both are kept.
LABEL_KINDS = {"HUMAN PRESCRIPTION DRUG": "prescription label", "HUMAN OTC DRUG": "over-the-counter label"}
KIND_ORDER = ["prescription label", "over-the-counter label", "label"]

# Common products sold only (or mainly) as combinations: (title, ingredient to
# search by, every active ingredient). Their single-ingredient search above
# finds nothing for sacubitril, hydrocodone or sulfamethoxazole.
COMBINATIONS = [
    ("hydrocodone and acetaminophen", "hydrocodone", ["HYDROCODONE", "ACETAMINOPHEN"]),
    ("oxycodone and acetaminophen", "oxycodone", ["OXYCODONE", "ACETAMINOPHEN"]),
    ("sulfamethoxazole and trimethoprim", "sulfamethoxazole", ["SULFAMETHOXAZOLE", "TRIMETHOPRIM"]),
    ("sacubitril and valsartan", "sacubitril", ["SACUBITRIL", "VALSARTAN"]),
    ("amoxicillin and clavulanate", "amoxicillin", ["AMOXICILLIN", "CLAVULANATE"]),
    ("lisinopril and hydrochlorothiazide", "lisinopril", ["LISINOPRIL", "HYDROCHLOROTHIAZIDE"]),
    ("losartan and hydrochlorothiazide", "losartan", ["LOSARTAN", "HYDROCHLOROTHIAZIDE"]),
    ("carbidopa and levodopa", "carbidopa", ["CARBIDOPA", "LEVODOPA"]),
    ("buprenorphine and naloxone", "buprenorphine", ["BUPRENORPHINE", "NALOXONE"]),
    ("fluticasone and salmeterol", "fluticasone", ["FLUTICASONE", "SALMETEROL"]),
    ("budesonide and formoterol", "budesonide", ["BUDESONIDE", "FORMOTEROL"]),
    ("sitagliptin and metformin", "sitagliptin", ["SITAGLIPTIN", "METFORMIN"]),
    ("amlodipine and benazepril", "amlodipine", ["AMLODIPINE", "BENAZEPRIL"]),
]


def _ingredients_match(label: dict, wanted: list[str]) -> bool:
    """True when the label's active ingredients are exactly ``wanted`` (salts allowed:
    METFORMIN matches METFORMIN HYDROCHLORIDE)."""
    of = label.get("openfda") or {}
    generics = of.get("generic_name") or []
    if len(generics) != 1:
        return False
    substances = [s.upper() for s in of.get("substance_name") or []]
    if not substances:
        if len(wanted) != 1 or " AND " in generics[0].upper() or "," in generics[0]:
            return False
        substances = [generics[0].upper()]
    if len(substances) != len(wanted):
        return False
    return all(any(s == w or s.startswith(w + " ") for s in substances) for w in wanted)


def pick_labels(results: list[dict], wanted: list[str]) -> list[tuple[str, dict]]:
    """[(kind, label)]: the most complete, most recent label of each kind
    (prescription, over-the-counter) whose active ingredients are ``wanted``."""
    best: dict[str, tuple] = {}
    for label in results:
        if not _ingredients_match(label, wanted):
            continue
        types = (label.get("openfda") or {}).get("product_type") or [""]
        kind = LABEL_KINDS.get(types[0], "label")
        key = (_sections_present(label), label.get("effective_time", ""))
        if kind not in best or key > best[kind][0]:
            best[kind] = (key, label)
    return [(kind, best[kind][1]) for kind in KIND_ORDER if kind in best]


def pick_single_ingredient_label(results: list[dict], drug: str) -> Optional[dict]:
    """The preferred single-ingredient label for ``drug`` (prescription first)."""
    picks = pick_labels(results, [drug.upper()])
    return picks[0][1] if picks else None


def openfda_search(search: str, cache: Path, offline: bool) -> list[dict]:
    """openFDA label search results, cached so a rebuild needs no network."""
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8")).get("results") or []
    if offline:
        return []
    query = urllib.parse.urlencode({"search": search, "limit": 100})
    try:
        data = json.loads(fetch(f"{OPENFDA_URL}?{query}", timeout=60))
    except urllib.error.HTTPError as exc:
        data = {"results": [], "error": f"HTTP {exc.code}"}
    cache.write_text(json.dumps(data), encoding="utf-8")
    time.sleep(0.3)  # openFDA allows 240 requests a minute without a key
    return data.get("results") or []


def _cache_name(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") + ".json"


def openfda_labels(drug: str, raw_dir: Path, offline: bool) -> list[tuple[str, dict]]:
    results = openfda_search(f'openfda.generic_name:"{drug}"', raw_dir / _cache_name(drug), offline)
    return pick_labels(results, [drug.upper()])


def openfda_combination_labels(title: str, search_drug: str, ingredients: list[str],
                               raw_dir: Path, offline: bool) -> list[tuple[str, dict]]:
    # The single-ingredient search usually returns the combinations too.
    results = openfda_search(f'openfda.generic_name:"{search_drug}"', raw_dir / _cache_name(search_drug), offline)
    picks = pick_labels(results, ingredients)
    if not picks:
        query = " AND ".join(f'openfda.generic_name:"{i.lower()}"' for i in ingredients)
        picks = pick_labels(openfda_search(query, raw_dir / _cache_name("combo " + title), offline), ingredients)
    return picks


def openfda_rows(label: dict, drug: str, kind: str = "label") -> Iterator[dict]:
    for key, field, cap in FDA_SECTIONS:
        text = clean(" ".join(label.get(key) or []))[:cap]
        for piece in chunk_text(text):
            yield {"source": "OpenFDA", "title": drug, "field": field,
                   "text": f"{drug} ({kind}) -- {field.replace('_', ' ')}. {piece}"}


# ── existing corpus, BM25, output ──────────────────────────────────────────
def existing_rows(path: Path, keep_sources: set[str], drop_titles: set[str]) -> Iterator[dict]:
    csv.field_size_limit(1 << 30)
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["source"] not in keep_sources or is_archived(row["title"]):
                continue
            if row["source"] == "OpenFDA" and row["title"].strip().lower() in drop_titles:
                continue
            yield {k: row[k] for k in ("source", "title", "field", "text")}


def biomedical_tokenizer():
    """The tokenizer src/retrieval/retriever.py queries with (kept identical)."""
    import nltk
    from nltk.stem import PorterStemmer

    local = ROOT / ".nltk_data"
    if local.exists() and str(local) not in nltk.data.path:
        nltk.data.path.insert(0, str(local))
    from nltk.corpus import stopwords

    # Same fallback as the retriever, so the index and the queries always agree
    # on this machine.
    try:
        stop = set(stopwords.words("english"))
    except Exception:
        try:
            nltk.download("stopwords", quiet=True)
            stop = set(stopwords.words("english"))
        except Exception:
            stop = set()
    stemmer = PorterStemmer()

    def tokenize(text: str) -> list[str]:
        text = re.sub(r"[^a-z0-9\s\-]", " ", str(text).lower())
        return [stemmer.stem(t) for t in text.split() if t not in stop and len(t) > 1]

    return tokenize


def write_corpus(rows: Iterable[dict], out_dir: Path) -> dict:
    from rank_bm25 import BM25Okapi

    tokenize = biomedical_tokenizer()
    counters: dict[str, int] = {}
    tokens: list[list[str]] = []
    counts: dict[str, int] = {}
    seen: set[tuple[str, str]] = set()
    csv_path = out_dir / "full_corpus_chunks.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            dedupe = (row["title"], row["text"])
            if dedupe in seen:
                continue
            seen.add(dedupe)
            n = counters.get(row["source"], 0)
            counters[row["source"]] = n + 1
            row = {"chunk_id": f"{row['source']}_{n}", **row}
            writer.writerow(row)
            tokens.append(tokenize(row["text"]))
            counts[row["source"]] = counts.get(row["source"], 0) + 1
            if len(tokens) % 50000 == 0:
                log(f"    {len(tokens):,} passages written")
    log(f"  building the BM25 index over {len(tokens):,} passages...")
    with open(out_dir / "bm25_index.pkl", "wb") as f:
        pickle.dump({"bm25": BM25Okapi(tokens)}, f, protocol=pickle.HIGHEST_PROTOCOL)
    return counts


def build(args: argparse.Namespace) -> dict:
    out_dir = Path(args.out)
    raw = out_dir / "raw"
    (raw / "openfda").mkdir(parents=True, exist_ok=True)
    base_csv = Path(args.base) / "full_corpus_chunks.csv"
    sources: dict[str, str] = {}

    # StatPearls
    statpearls_archive = None
    if not args.skip_statpearls:
        statpearls_archive = raw / "statpearls_NBK430685.tar.gz"
        if not statpearls_archive.exists():
            if args.offline:
                statpearls_archive = None
            else:
                log("Downloading StatPearls from NCBI (a large file; this takes a while)...")
                fetch(STATPEARLS_URL, statpearls_archive, timeout=600)
    sources["StatPearls"] = "full NCBI bulk file" if statpearls_archive else "corpus/ (archived removed)"

    # MedlinePlus
    medline_xml = None
    if not args.skip_medlineplus:
        medline_xml = raw / "medlineplus_topics.xml"
        if not medline_xml.exists():
            if args.offline:
                medline_xml = None
            else:
                log("Downloading MedlinePlus health topics...")
                url = latest_medlineplus_url(fetch(MEDLINEPLUS_INDEX_URL).decode("utf-8", "replace"))
                log(f"  {url}")
                fetch(url, medline_xml, timeout=600)
    sources["MedlinePlus"] = "health topics XML" if medline_xml else "not included"

    # openFDA
    labels: dict[str, list[tuple[str, dict]]] = {}
    if not args.skip_openfda:
        log(f"Fetching openFDA labels for {len(DRUGS)} medicines and {len(COMBINATIONS)} combinations...")
        missing = []
        for i, drug in enumerate(DRUGS, 1):
            picks = openfda_labels(drug, raw / "openfda", args.offline)
            if picks:
                labels[drug] = picks
            else:
                missing.append(drug)
            if i % 25 == 0:
                log(f"    {i}/{len(DRUGS)}")
        for title, search_drug, ingredients in COMBINATIONS:
            picks = openfda_combination_labels(title, search_drug, ingredients, raw / "openfda", args.offline)
            if picks:
                labels[title] = picks
            else:
                missing.append(title)
        n_labels = sum(len(p) for p in labels.values())
        log(f"  openFDA: {n_labels} labels for {len(labels)} medicines (prescription and over-the-counter)"
            + (f"; none found for: {', '.join(missing)}" if missing else ""))
    sources["OpenFDA"] = (f"{sum(len(p) for p in labels.values())} labels for {len(labels)} medicines"
                          if labels else "corpus/")

    keep = {"OpenFDA"} | ({"StatPearls"} if statpearls_archive is None else set())
    # corpus/ titles OpenFDA chunks by drug name. Its passages for a medicine
    # fetched here are replaced, including the generic "insulin" ones now covered
    # by "insulin glargine", "insulin lispro" and the other specific labels.
    replaced = {d.lower() for d in labels} | {d.lower().split()[0] for d in labels}

    def all_rows() -> Iterator[dict]:
        yield from existing_rows(base_csv, keep, replaced)
        if statpearls_archive is not None:
            yield from statpearls_rows(statpearls_archive, args.statpearls_limit)
        if medline_xml is not None:
            yield from medlineplus_rows(medline_xml)
        for drug, picks in labels.items():
            for kind, label in picks:
                yield from openfda_rows(label, drug, kind)

    log("Writing the corpus...")
    counts = write_corpus(all_rows(), out_dir)
    manifest = {
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "passages": counts, "total": sum(counts.values()), "sources": sources,
        "licenses": {"StatPearls": "CC BY-NC-ND 4.0 (non-commercial use)",
                     "MedlinePlus": "public domain (U.S. National Library of Medicine)",
                     "OpenFDA": "public domain (U.S. FDA)"},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(ROOT / "corpus_app"))
    parser.add_argument("--base", default=str(ROOT / "corpus"), help="the existing corpus to start from")
    parser.add_argument("--skip-statpearls", action="store_true")
    parser.add_argument("--skip-medlineplus", action="store_true")
    parser.add_argument("--skip-openfda", action="store_true")
    parser.add_argument("--offline", action="store_true", help="use only files already in corpus_app/raw")
    parser.add_argument("--statpearls-limit", type=int, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if Path(args.out).resolve() == Path(args.base).resolve():
        parser.error("--out must differ from --base: the paper's corpus is never overwritten")
    t0 = time.time()
    manifest = build(args)
    log(f"\nDone in {(time.time() - t0) / 60:.1f} min: {manifest['total']:,} passages "
        f"({', '.join(f'{k} {v:,}' for k, v in manifest['passages'].items())}) in {args.out}")
    log("Next: set CORPUS_DIR=corpus_app and CHROMA_DB_DIR=chroma_db_app in .env, then restart the app.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
