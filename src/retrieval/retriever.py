"""Hybrid retrieval engine: BM25 (sparse) + ChromaDB (dense) + RRF + MedCPT reranking."""
import os
import pickle
import re
from pathlib import Path
from typing import List, Tuple, Dict, Any, Optional

import chromadb
import nltk
import pandas as pd
import torch
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sentence_transformers import CrossEncoder, SentenceTransformer

from src.config import CHROMA_DB_DIR, CORPUS_DIR

from pathlib import Path
_local_nltk = Path(__file__).resolve().parent.parent.parent / ".nltk_data"
if _local_nltk.exists() and str(_local_nltk) not in nltk.data.path:
    nltk.data.path.insert(0, str(_local_nltk))

try:
    STOPWORDS = set(stopwords.words("english"))
except Exception:
    try:
        nltk.download("stopwords", quiet=True)
        STOPWORDS = set(stopwords.words("english"))
    except Exception:
        # Offline and no nltk_data: use the bundled copy rather than no stopwords,
        # which would change BM25 tokenisation.
        from src.agents.verifier import STOPWORDS as _BUNDLED

        STOPWORDS = set(_BUNDLED)
stemmer = PorterStemmer()

SOURCE_WEIGHTS = {"StatPearls": 1.3, "OpenFDA": 1.1, "MedlinePlus": 1.2, "MedQuAD": 0.8}
MEDICATION_BM25_REPEAT = 4
MEDICATION_TITLE_BOOST = 1.6


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


DEVICE = get_device()
print(f"[RAG] Using compute device: {DEVICE}")

# 1. Load BM25 Index & Corpus Chunks
print("[RAG 1/3] Loading BM25 index and corpus chunks...")
from src.config import ROOT as _ROOT

_PAPER_CORPUS = _ROOT / "corpus"
if (CORPUS_DIR != _PAPER_CORPUS
        and not ((CORPUS_DIR / "bm25_index.pkl").exists() and (CORPUS_DIR / "full_corpus_chunks.csv").exists())):
    # e.g. CORPUS_DIR=corpus_app set before scripts/build_app_corpus.py finished
    print(f"[RAG] WARNING: {CORPUS_DIR} is not built yet; using the paper corpus in {_PAPER_CORPUS}. "
          "Run scripts/build_app_corpus.py to build it.")
    CORPUS_DIR = _PAPER_CORPUS
print(f"[RAG] Corpus: {CORPUS_DIR}")
bm25_path = CORPUS_DIR / "bm25_index.pkl"
chunks_path = CORPUS_DIR / "full_corpus_chunks.csv"

if not bm25_path.exists() or not chunks_path.exists():
    raise FileNotFoundError(f"Missing corpus assets in {CORPUS_DIR}. Expected bm25_index.pkl and full_corpus_chunks.csv")

with open(bm25_path, "rb") as f:
    bm25 = pickle.load(f)["bm25"]
chunks_df = pd.read_csv(chunks_path)

# Words that appear in drug-label titles but name no medicine on their own
# ("valproic acid", "potassium chloride"); matching them would boost every label
# with that word for a question like "acid reflux".
_NON_DRUG_TITLE_WORDS = {"and", "acid", "chloride", "sulfate", "sodium", "vitamin", "glycol", "polyethylene",
                         "ferrous", "mononitrate", "hydrochloride"}


def _medication_names(titles) -> set:
    """Drug-label titles plus each distinctive word in them, so a question that
    says "hydrocodone" finds the "hydrocodone and acetaminophen" label."""
    names = set()
    for title in titles:
        names.add(title)
        names.update(w for w in re.findall(r"[a-z][a-z\-]+", title)
                     if len(w) > 3 and w not in _NON_DRUG_TITLE_WORDS)
    return names


KNOWN_MEDICATIONS = _medication_names(
    chunks_df.loc[chunks_df["source"] == "OpenFDA", "title"].dropna().str.lower().str.strip().unique()
)

# 2. ChromaDB Client & Lazy Embedder
print("[RAG 2/3] Connecting to ChromaDB...")
chroma_client = chromadb.PersistentClient(path=str(CHROMA_DB_DIR))
try:
    # Read-only use: never create the collection here, or an empty one with the
    # wrong distance would block scripts/index_chroma.py from choosing cosine.
    collection = chroma_client.get_collection(name="medical_corpus")
    coll_count = collection.count()
    print(f"[RAG] Dense index: {coll_count} chunks "
          f"({(collection.metadata or {}).get('hnsw:space', 'l2')} distance)")
except Exception as e:
    print(f"[RAG] No dense index in {CHROMA_DB_DIR} ({e}); retrieval uses BM25 only. "
          "Build it with: python scripts/index_chroma.py")
    collection = None
    coll_count = 0

print(f"[RAG] Loading S-PubMedBERT embedder on {DEVICE}...")
try:
    embedder = SentenceTransformer("pritamdeka/S-PubMedBert-MS-MARCO", device=DEVICE)
except Exception as exc:
    print(f"Warning loading embedder on {DEVICE}, falling back to CPU: {exc}")
    embedder = SentenceTransformer("pritamdeka/S-PubMedBert-MS-MARCO", device="cpu")


def get_embedder() -> SentenceTransformer:
    return embedder


# 3. Load MedCPT Neural Cross-Encoder Reranker
print(f"[RAG 3/3] Loading MedCPT neural cross-encoder reranker on {DEVICE}...")
reranker = CrossEncoder("ncbi/MedCPT-Cross-Encoder", device=DEVICE, trust_remote_code=True)
print("[RAG] Hybrid RAG pipeline ready.")


SECTION_CANDIDATES = 12


def biomedical_tokenize(text: str) -> List[str]:
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s\-]", " ", text)
    return [stemmer.stem(t) for t in text.split() if t not in STOPWORDS and len(t) > 1]


_HAS_DIGIT = re.compile(r"\d")


def extract_intent(vignette_text: str) -> str:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", vignette_text.strip()) if s.strip()]
    if len(sentences) <= 6:
        return vignette_text
    presentation = sentences[0]
    lead_in = sentences[-1]
    findings = [
        s
        for s in sentences[1:-1]
        if any(
            k in s.lower()
            for k in [
                "shows", "reveals", "diagnosed", "treatment", "elevated",
                "decreased", "positive", "mass", "pain", "history of",
            ]
        )
        or _HAS_DIGIT.search(s)
        or any(med in s.lower() for med in KNOWN_MEDICATIONS)
    ]
    intent_query = f"{presentation} {' '.join(findings)} {lead_in}".strip()
    # Query expansion for colloquial / ambiguous clinical terms
    expanded = intent_query
    if re.search(r"\bbicuspid\b", intent_query, re.I) and "aortic" not in intent_query.lower():
        expanded += " bicuspid aortic valve aortic stenosis aortopathy"
    if re.search(r"\bheart\s*pain\b", intent_query, re.I):
        expanded += " cardiac chest pain angina myocardial"
    if re.search(
        r"\b(?:period|menstruat\w*|bleeding)\b.{0,40}\b(?:continu\w*|non[- ]?stop|constant\w*|weeks|months|heavy|prolong\w*)\b"
        r"|\b(?:continu\w*|non[- ]?stop|constant\w*|heavy|prolong\w*)\b.{0,40}\b(?:period|menstruat\w*)\b",
        intent_query, re.I,
    ):
        expanded += " menorrhagia abnormal uterine bleeding prolonged heavy menstrual bleeding"
    return expanded.strip()


def extract_medication_entities(text: str) -> List[str]:
    words = re.findall(r"[a-zA-Z][a-zA-Z\-]+", text.lower())
    seen = []
    for w in words:
        if w in KNOWN_MEDICATIONS and w not in seen:
            seen.append(w)
    return seen


def retrieve_context(vignette_text: str, top_k: int = 3, patient: bool = False) -> List[Tuple[str, str, Dict[str, Any]]]:
    """Top passages for a question. ``patient`` (consultations only) weights and
    selects plain-language patient sources first; benchmark runs never set it."""
    intent_query = extract_intent(vignette_text)
    from src.retrieval.selection import allergy_only

    medication_entities = [e for e in extract_medication_entities(intent_query)
                           if not allergy_only(e, intent_query)]

    def title_matches_entity(meta):
        if not medication_entities:
            return False
        title = str(meta.get("title", "")).lower()
        return any(entity in title for entity in medication_entities)

    # 1. Sparse Lexical Retrieval via BM25 (always available across every chunk)
    tokens = biomedical_tokenize(intent_query)
    for entity in medication_entities:
        tokens.extend(biomedical_tokenize(entity) * MEDICATION_BM25_REPEAT)
    sparse_scores = bm25.get_scores(tokens)
    top_sparse_idx = sparse_scores.argsort()[::-1][:30]
    sparse_tuples = [
        (
            chunks_df.iloc[i]["chunk_id"],
            chunks_df.iloc[i]["text"],
            chunks_df.iloc[i][["source", "title", "field"]].to_dict(),
        )
        for i in top_sparse_idx
    ]

    # 1b. The named drug's label sections that answer this kind of question,
    # so the reranker can choose them even when BM25 ranked them low.
    from src.retrieval.selection import wanted_sections

    sections = wanted_sections(vignette_text) if medication_entities else ()
    if sections:
        titles = chunks_df["title"].astype(str).str.lower().str.strip()
        for entity in medication_entities[:2]:
            rows = chunks_df[(titles == entity) & chunks_df["field"].isin(sections)]
            for _, row in rows.head(SECTION_CANDIDATES).iterrows():
                sparse_tuples.append((row["chunk_id"], row["text"], row[["source", "title", "field"]].to_dict()))

    # 2. Dense Vector Retrieval via ChromaDB (if indexed)
    dense_tuples = []
    if collection is not None and collection.count() > 0:
        try:
            emb = get_embedder()
            query_emb = emb.encode([intent_query], normalize_embeddings=True).tolist()
            dense_res = collection.query(query_embeddings=query_emb, n_results=min(25, collection.count()))
            if dense_res and dense_res.get("ids") and len(dense_res["ids"][0]) > 0:
                dense_tuples = list(zip(dense_res["ids"][0], dense_res["documents"][0], dense_res["metadatas"][0]))
        except Exception as exc:
            print(f"Warning: Dense ChromaDB query error: {exc}")

    # 3. RRF Fusion (matched by chunk id, so a passage both found counts once, twice as strongly)
    from src.retrieval.selection import fuse

    from src.retrieval.selection import PATIENT_SOURCE_WEIGHTS

    weights = PATIENT_SOURCE_WEIGHTS if patient else SOURCE_WEIGHTS

    def weight(meta):
        w = weights.get(meta.get("source"), 1.0)
        return w * MEDICATION_TITLE_BOOST if title_matches_entity(meta) else w

    candidates = fuse([dense_tuples, sparse_tuples], weight, limit=35 + (SECTION_CANDIDATES * 2 if sections else 0))
    if not candidates:
        return []

    # 4. Neural Cross-Encoder Reranking via MedCPT
    pairs = [(intent_query, text) for _, text, _ in candidates]
    c_scores = reranker.predict(pairs, batch_size=16, show_progress_bar=False)
    scored = sorted(zip(candidates, c_scores), key=lambda x: x[1], reverse=True)

    from src.retrieval.selection import PLAIN_LANGUAGE_WINDOW, select_passages, select_patient_passages

    deduped = []
    seen = set()
    for (cid, text, meta), score in scored:
        if cid not in seen:
            seen.add(cid)
            meta_copy = dict(meta)
            meta_copy["cross_score"] = float(score)
            deduped.append((cid, text, meta_copy))
        if len(deduped) >= max(top_k, PLAIN_LANGUAGE_WINDOW, 12 if sections else 0):
            break
    from src.retrieval.selection import ensure_section

    chosen = select_patient_passages(deduped, top_k) if patient else select_passages(deduped, top_k)
    return ensure_section(chosen, deduped, sections)
