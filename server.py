from fastapi import FastAPI, Query, Body
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse

# --- App ---
app = FastAPI()

# serve UI at /ui if you have ui/index.html
app.mount("/ui", StaticFiles(directory="ui", html=True), name="ui")


@app.get("/", response_class=HTMLResponse)
def root():
    """Serve the UI at root if available; otherwise show a minimal message."""
    import pathlib

    index = pathlib.Path("ui/index.html")
    if index.exists():
        return FileResponse(index)
    return "<h1>Alexandria is running</h1>"

# --- Search + Connect/Synthesize (Chroma + embeddings; optional local LLM) ---
import os
import pathlib
from typing import Any, Dict, List, Optional
from urllib.parse import quote
from datetime import datetime

import chromadb
from sentence_transformers import SentenceTransformer

# Optional local LLM
USE_LOCAL_LLM = os.getenv("USE_LOCAL_LLM", "false").lower() in {"1", "true", "yes", "on"}
LLM_MODEL_PATH = os.getenv("LLM_MODEL_PATH", "./models/local-llm.gguf")
LLM_CTX_SIZE = int(os.getenv("LLM_CTX_SIZE", "4096"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "512"))

try:
    from llama_cpp import Llama  # type: ignore
except Exception:  # pragma: no cover
    Llama = None  # type: ignore


ROOT_DIR = pathlib.Path(__file__).parent.resolve()
VAULT_PATH = pathlib.Path(os.getenv("VAULT_PATH", ROOT_DIR / "AlexandriaVault")).resolve()
CHROMA_DB_PATH = pathlib.Path(os.getenv("CHROMA_DB_PATH", VAULT_PATH / ".index")).resolve()
MODEL_EMBEDDINGS = os.getenv("MODEL_EMBEDDINGS", "BAAI/bge-small-en-v1.5")

_client: Optional[chromadb.Client] = None
_collection = None
_embedder: Optional[SentenceTransformer] = None
_llm: Optional[Any] = None


def get_client() -> chromadb.Client:
    global _client
    if _client is None:
        CHROMA_DB_PATH.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=str(CHROMA_DB_PATH))
    return _client


def get_collection():
    global _collection
    if _collection is None:
        _collection = get_client().get_or_create_collection(name="alexandria")
    return _collection


def get_embedder() -> SentenceTransformer:
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer(MODEL_EMBEDDINGS)
    return _embedder


def get_local_llm():
    global _llm
    if not USE_LOCAL_LLM:
        return None
    if _llm is not None:
        return _llm
    if Llama is None:
        return None
    model_path = pathlib.Path(LLM_MODEL_PATH)
    if not model_path.exists():
        return None
    _llm = Llama(model_path=str(model_path), n_ctx=LLM_CTX_SIZE, n_threads=os.cpu_count() or 4)
    return _llm


def call_local_llm(prompt: str, max_tokens: int = LLM_MAX_TOKENS) -> Optional[str]:
    llm = get_local_llm()
    if llm is None:
        return None
    try:
        out = llm(  # type: ignore
            prompt=prompt,
            max_tokens=max_tokens,
            stop=["</analysis>", "</summary>"],
            echo=False,
            temperature=0.2,
        )
        txt = out.get("choices", [{}])[0].get("text", "")
        return txt.strip()
    except Exception:
        return None


@app.get("/search")
def search(q: str = Query(..., description="Query string"), top_k: int = Query(10, ge=1, le=50)) -> Dict[str, Any]:
    query = (q or "").strip()
    if not query:
        return {"query": q, "results": []}

    collection = get_collection()
    embedder = get_embedder()

    query_vec = embedder.encode([query], normalize_embeddings=True).tolist()[0]
    res = collection.query(query_embeddings=[query_vec], n_results=top_k)

    docs: List[str] = res.get("documents", [[]])[0]
    metadatas: List[Dict[str, Any]] = res.get("metadatas", [[]])[0]
    ids: List[str] = res.get("ids", [[]])[0]

    def obsidian_link(abs_path: str) -> str:
        return f"obsidian://open?path={quote(abs_path)}"

    results = []
    for doc, meta, _id in zip(docs, metadatas, ids):
        abs_path = meta.get("abs_path") or ""
        rel_path = meta.get("rel_path") or ""
        results.append(
            {
                "text": doc,
                "path": rel_path or abs_path,
                "obsidian_url": obsidian_link(abs_path) if abs_path else None,
                "title": meta.get("title"),
                "id": _id,
            }
        )

    return {"query": q, "results": results}


# -------------- Doc helpers --------------

def read_markdown_rel(rel_path: str) -> Optional[str]:
    try:
        safe_rel = rel_path.lstrip("/\\")
        abs_path = (VAULT_PATH / safe_rel).resolve()
        if not abs_path.is_file() or (VAULT_PATH not in abs_path.parents and abs_path != VAULT_PATH):
            return None
        return abs_path.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None


def extract_title(markdown_text: str) -> str:
    for line in markdown_text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("# "):
            return line.lstrip("# ").strip()
        return line
    return "Untitled"


def sanitize_filename(name: str) -> str:
    return "".join(c for c in name if c not in "\\/:*?\"<>|").strip()


@app.get("/doc")
def get_doc(path: str = Query(..., description="Relative path within vault")) -> Dict[str, Any]:
    text = read_markdown_rel(path)
    if text is None:
        return {"error": "not_found", "path": path}
    title = extract_title(text)
    abs_path = str((VAULT_PATH / path).resolve())
    return {
        "path": path,
        "title": title,
        "text": text,
        "obsidian_url": f"obsidian://open?path={quote(abs_path)}",
    }


@app.post("/save")
def save_note(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    """Create or update a note.
    payload: { path?: str, title?: str, body: str, folder?: str }
    - If path is provided, update that file (within vault).
    - If not, create under `folder` (default Inbox) using title + timestamp.
    """
    path = (payload.get("path") or "").strip()
    title = (payload.get("title") or "").strip()
    body = (payload.get("body") or "").rstrip() + "\n"
    folder = (payload.get("folder") or "Inbox").strip().strip("/\\")

    now = datetime.now()
    date_header = now.strftime("%m/%d/%y")

    if path:
        safe_rel = path.lstrip("/\\")
        abs_path = (VAULT_PATH / safe_rel).resolve()
        if not (VAULT_PATH in abs_path.parents or abs_path == VAULT_PATH):
            return {"error": "invalid_path"}
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        if title and not body.lstrip().startswith("# "):
            body = f"# {title}\n\nDate: {date_header}\n\n" + body
        abs_path.write_text(body, encoding="utf-8")
        return {
            "path": str(abs_path.relative_to(VAULT_PATH)),
            "obsidian_url": f"obsidian://open?path={quote(str(abs_path))}",
        }

    # Create new under folder (default: Inbox)
    if not title:
        title = "Untitled"
    filename = sanitize_filename(title)
    timestamp = now.strftime("%m-%d-%y %H-%M")
    final_name = f"{filename} {timestamp}.md"

    base_dir = (VAULT_PATH / folder).resolve()
    if not (VAULT_PATH in base_dir.parents or base_dir == VAULT_PATH):
        return {"error": "invalid_folder"}
    base_dir.mkdir(parents=True, exist_ok=True)

    abs_path = base_dir / final_name
    content = f"# {title}\n\nDate: {date_header}\n\n{body}"
    abs_path.write_text(content, encoding="utf-8")

    return {
        "path": str(abs_path.relative_to(VAULT_PATH)),
        "obsidian_url": f"obsidian://open?path={quote(str(abs_path))}",
    }


# -------------- Synthesize --------------

@app.post("/synthesize")
def synthesize(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    paths: List[str] = payload.get("paths") or []
    out_title: Optional[str] = payload.get("title")
    if not isinstance(paths, list) or not paths:
        return {"error": "no_paths"}
    # Read all texts
    docs: List[Dict[str, str]] = []
    for p in paths[:20]:
        txt = read_markdown_rel(p)
        if not txt:
            continue
        title = extract_title(txt)
        docs.append({"path": p, "title": title, "text": txt})
    if not docs:
        return {"error": "no_docs"}

    # Compose synthesis
    if USE_LOCAL_LLM and get_local_llm() is not None:
        parts = []
        for d in docs:
            parts.append(f"<doc title=\"{d['title']}\" path=\"{d['path']}\">\n{d['text'][:8000]}\n</doc>")
        prompt = f"""
<analysis>
You are Alexandria's local assistant. Synthesize a concise, useful document based only on the provided notes.
- Organize with clear sections and bullets.
- Attribute claims with inline citations like [^1], [^2] mapping to Sources.
- Keep it actionable and specific. No hallucinations.
</analysis>

{chr(10).join(parts)}

<instructions>
Write a cohesive brief with:
- Executive summary (3-6 bullets)
- Key insights
- Open questions / risks
- Next actions (2-6 bullets)
- Sources (map [^n] to file names)
</instructions>

<summary>
"""
        summary = call_local_llm(prompt, max_tokens=LLM_MAX_TOKENS) or ""
    else:
        # Fallback: structured merge without adding another H1
        sections = [
            "## Combined Notes",
            "\n\n".join(f"### {d['title']}\n\n{d['text']}" for d in docs),
        ]
        summary = "\n\n".join(sections)

    # Write new note
    now = datetime.now()
    date_header = now.strftime("%m/%d/%y")
    date_for_filename = now.strftime("%m-%d-%y %H-%M")
    default_title = out_title or f"Synthesis {date_for_filename}"
    safe_filename = "".join(c for c in default_title if c not in "\\/:*?\"<>|").strip()
    notes_dir = VAULT_PATH / "Notes"
    notes_dir.mkdir(parents=True, exist_ok=True)
    rel_out = f"Notes/{safe_filename}.md"
    abs_out = notes_dir / f"{safe_filename}.md"

    # Build content with sources
    sources_lines: List[str] = []
    for d in docs:
        source_abs = (VAULT_PATH / d["path"]).resolve()
        url = f"obsidian://open?path={quote(str(source_abs))}"
        sources_lines.append(f"- [{d['title']}]({url})")
    content = f"""# {default_title}

Date: {date_header}

{summary}

## Sources
{chr(10).join(sources_lines)}
"""
    abs_out.write_text(content, encoding="utf-8")

    return {
        "path": rel_out,
        "title": default_title,
        "obsidian_url": f"obsidian://open?path={quote(str(abs_out.resolve()))}",
    }
