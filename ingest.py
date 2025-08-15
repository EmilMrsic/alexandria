import os
import pathlib
import hashlib
from typing import List, Dict, Any, Tuple

from dotenv import load_dotenv
from tqdm import tqdm

import chromadb
from sentence_transformers import SentenceTransformer

# Load .env
load_dotenv()

ROOT_DIR = pathlib.Path(__file__).parent.resolve()
VAULT_PATH = pathlib.Path(os.getenv("VAULT_PATH", ROOT_DIR / "AlexandriaVault")).resolve()
CHROMA_DB_PATH = pathlib.Path(os.getenv("CHROMA_DB_PATH", VAULT_PATH / ".index")).resolve()
MODEL_EMBEDDINGS = os.getenv("MODEL_EMBEDDINGS", "BAAI/bge-small-en-v1.5")


def find_markdown_files(vault_dir: pathlib.Path) -> List[pathlib.Path]:
    files: List[pathlib.Path] = []
    for root, dirs, filenames in os.walk(vault_dir):
        root_path = pathlib.Path(root)
        # Skip /Media subtree except .ocr.md
        if (root_path / "Media").exists() and str(root_path).endswith(str(vault_dir / "Media")):
            # Let traversal continue into media; we'll filter files below
            pass
        for name in filenames:
            if not name.endswith(".md"):
                continue
            fp = root_path / name
            if fp.is_relative_to(vault_dir / "Media") and not name.endswith(".ocr.md"):
                continue
            files.append(fp)
    return files


def read_text(path: pathlib.Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="utf-8", errors="ignore")


def extract_title(markdown_text: str) -> str:
    for line in markdown_text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("# "):
            return line.lstrip("# ").strip()
        return line
    return "Untitled"


def chunk_text(text: str, chunk_chars: int = 2000, overlap_chars: int = 200) -> List[str]:
    text = text.strip()
    if not text:
        return []
    chunks: List[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + chunk_chars)
        chunk = text[start:end]
        chunks.append(chunk)
        if end == n:
            break
        start = max(0, end - overlap_chars)
    return chunks


def compute_ids(file_path: pathlib.Path, num_chunks: int) -> List[str]:
    base = hashlib.md5(str(file_path).encode("utf-8")).hexdigest()[:12]
    return [f"{base}:{i}" for i in range(num_chunks)]


def upsert_chunks(
    collection,
    file_path: pathlib.Path,
    chunks: List[str],
    title: str,
    embedder: SentenceTransformer,
):
    if not chunks:
        return 0

    abs_path = str(file_path.resolve())
    rel_path = str(file_path.relative_to(VAULT_PATH)) if VAULT_PATH in file_path.parents else str(file_path.name)

    ids = compute_ids(file_path, len(chunks))
    embeddings = embedder.encode(chunks, normalize_embeddings=True).tolist()
    metadatas = [
        {
            "abs_path": abs_path,
            "rel_path": rel_path,
            "title": title,
        }
        for _ in chunks
    ]

    # Prefer upsert if available
    if hasattr(collection, "upsert"):
        collection.upsert(ids=ids, embeddings=embeddings, metadatas=metadatas, documents=chunks)
    else:
        # Fallback: try add; if ids exist, delete then add
        try:
            collection.add(ids=ids, embeddings=embeddings, metadatas=metadatas, documents=chunks)
        except Exception:
            try:
                collection.delete(ids=ids)
            except Exception:
                pass
            collection.add(ids=ids, embeddings=embeddings, metadatas=metadatas, documents=chunks)

    return len(chunks)


def main() -> None:
    print(f"VAULT_PATH: {VAULT_PATH}")
    print(f"CHROMA_DB_PATH: {CHROMA_DB_PATH}")

    CHROMA_DB_PATH.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(CHROMA_DB_PATH))
    collection = client.get_or_create_collection(name="alexandria")

    embedder = SentenceTransformer(MODEL_EMBEDDINGS)

    files = find_markdown_files(VAULT_PATH)
    if not files:
        print("No Markdown files found. Add some notes to your vault and re-run.")
        return

    total_chunks = 0
    for fp in tqdm(files, desc="Indexing", unit="file"):
        text = read_text(fp)
        title = extract_title(text)
        chunks = chunk_text(text, chunk_chars=2000, overlap_chars=200)
        total_chunks += upsert_chunks(collection, fp, chunks, title, embedder)

    print(f"Indexed {len(files)} files, {total_chunks} chunks.")


if __name__ == "__main__":
    main()
