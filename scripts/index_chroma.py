"""Build the dense (embedding) index that hybrid retrieval fuses with BM25.

    python scripts/index_chroma.py                                  # the corpus .env points at
    python scripts/index_chroma.py --corpus-dir corpus --chroma-dir chroma_db          # paper
    python scripts/index_chroma.py --corpus-dir corpus_app --chroma-dir chroma_db_app  # app

Embeds every chunk with S-PubMedBERT (MS MARCO) into a ChromaDB collection
using cosine distance. Resumes where it stopped. Use a GPU: ~31k chunks take a
few minutes on an RTX 4060 and hours on a CPU. Stop the MedLM app first (both
open the same database files).
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # run as: python scripts/index_chroma.py

COLLECTION = "medical_corpus"
EMBED_MODEL = "pritamdeka/S-PubMedBert-MS-MARCO"
SPACE = "cosine"


def _device() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def open_collection(client):
    """The collection to fill, recreated if it is empty or uses another distance."""
    coll = client.get_or_create_collection(name=COLLECTION, metadata={"hnsw:space": SPACE})
    space = (coll.metadata or {}).get("hnsw:space", "l2")
    if space != SPACE:
        if coll.count():
            print(f"The existing index uses {space} distance; delete the folder and run again.")
            sys.exit(1)
        client.delete_collection(COLLECTION)
        coll = client.create_collection(name=COLLECTION, metadata={"hnsw:space": SPACE})
    return coll


def main(argv=None) -> int:
    import pandas as pd

    from src import config

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--corpus-dir", type=Path, default=config.CORPUS_DIR)
    ap.add_argument("--chroma-dir", type=Path, default=config.CHROMA_DB_DIR)
    ap.add_argument("--batch-size", type=int, default=128)
    args = ap.parse_args(argv)
    corpus_dir = args.corpus_dir if args.corpus_dir.is_absolute() else ROOT / args.corpus_dir
    chroma_dir = args.chroma_dir if args.chroma_dir.is_absolute() else ROOT / args.chroma_dir

    import chromadb
    from sentence_transformers import SentenceTransformer

    device = _device()
    chunks_path = corpus_dir / "full_corpus_chunks.csv"
    chunks_df = pd.read_csv(chunks_path)
    total = len(chunks_df)
    print(f"Corpus {chunks_path}: {total} chunks. Index {chroma_dir}. Device {device}.")
    if device == "cpu":
        print("No GPU found: this will be slow (hours). It resumes if stopped.")

    client = chromadb.PersistentClient(path=str(chroma_dir))
    collection = open_collection(client)
    done = collection.count()
    if done:
        # Indexing resumes by position, which is only valid for the same corpus.
        last = chunks_df.iloc[min(done, total) - 1]
        found = collection.get(ids=[str(last["chunk_id"])])
        same = bool(found.get("ids")) and (found.get("documents") or [""])[0] == str(last["text"])
        if done > total or not same:
            print(f"{chroma_dir} was built from a different version of {corpus_dir}.\n"
                  f"Delete the folder {chroma_dir} and run this script again.")
            return 1
    if done >= total:
        print(f"Already complete: {done} chunks.")
        return 0

    embedder = SentenceTransformer(EMBED_MODEL, device=device)
    t0 = time.time()
    for i in range(done, total, args.batch_size):
        batch = chunks_df.iloc[i: i + args.batch_size]
        ids = batch["chunk_id"].astype(str).tolist()
        texts = batch["text"].fillna("").astype(str).tolist()
        metas = batch[["source", "title", "field"]].fillna("").astype(str).to_dict(orient="records")
        emb = embedder.encode(texts, batch_size=args.batch_size, show_progress_bar=False,
                              normalize_embeddings=True).tolist()
        collection.add(ids=ids, documents=texts, metadatas=metas, embeddings=emb)
        n = min(i + args.batch_size, total)
        if (n // args.batch_size) % 20 == 0 or n == total:
            rate = (n - done) / max(time.time() - t0, 1e-6)
            print(f"  {n}/{total} ({100 * n / total:.0f}%), {rate:.0f} chunks/s, "
                  f"about {(total - n) / max(rate, 1e-6) / 60:.0f} min left", flush=True)
    print(f"Done: {collection.count()} chunks in {(time.time() - t0) / 60:.1f} min.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
