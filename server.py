from fastapi import FastAPI, Query, Body, UploadFile, File, Form, Request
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
from typing import Any, Dict, List, Optional, Tuple, Set
from urllib.parse import quote, urlparse
from datetime import datetime
import tempfile
import hashlib
import subprocess
import shutil
import io
import zipfile
import json
import re
import urllib.request
import threading
import uuid
import glob

import chromadb
import requests
from sentence_transformers import SentenceTransformer

# Optional local LLM (default ON with local file; will fall back to Ollama if missing)
USE_LOCAL_LLM = os.getenv("USE_LOCAL_LLM", "true").lower() in {"1", "true", "yes", "on"}
LLM_MODEL_PATH = os.getenv("LLM_MODEL_PATH", "./models/llama-3.2-3b-instruct.Q4_K_M.gguf")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:3b-instruct")
_ollama_model: str = OLLAMA_MODEL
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
INGEST_JOBS: Dict[str, Dict[str, Any]] = {}
PROMPTS_PATH = (ROOT_DIR / "prompts.json").resolve()
# Runtime-editable prompt snippets
PROMPTS: Dict[str, str] = {}
try:
    if PROMPTS_PATH.exists():
        PROMPTS = json.loads(PROMPTS_PATH.read_text(encoding="utf-8")) or {}
except Exception:
    PROMPTS = {}

def _job_log(job_id: Optional[str], message: str) -> None:
    try:
        if not job_id:
            return
        job = INGEST_JOBS.get(job_id)
        if job is None:
            return
        logs = job.get("logs")
        if logs is None:
            logs = []
            job["logs"] = logs
        logs.append(message)
    except Exception:
        pass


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


def _call_ollama(prompt: str, max_tokens: int = LLM_MAX_TOKENS) -> Optional[str]:
    try:
        resp = requests.post(
            f"{OLLAMA_HOST}/api/generate",
            json={
                "model": _ollama_model,
                "prompt": prompt,
                "options": {"num_ctx": LLM_CTX_SIZE, "temperature": 0.2, "num_predict": max_tokens},
                "stream": False,
            },
            timeout=120,
        )
        if resp.ok:
            data = resp.json()
            return str(data.get("response", "")).strip()
        return None
    except Exception:
        return None


def call_local_llm(prompt: str, max_tokens: int = LLM_MAX_TOKENS) -> Optional[str]:
    # Try direct llama.cpp first (local GGUF). If unavailable, fall back to Ollama API.
    llm = get_local_llm()
    if llm is not None:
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
            pass
    # Fallback to Ollama if available
    return _call_ollama(prompt, max_tokens=max_tokens)


# -------------- LLM management --------------

@app.get("/llm/status")
def llm_status() -> Dict[str, Any]:
    gguf_path = str(pathlib.Path(LLM_MODEL_PATH).resolve())
    gguf_available = pathlib.Path(LLM_MODEL_PATH).exists()
    # Try list Ollama models (ignore errors)
    models: List[str] = []
    try:
        r = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=5)
        if r.ok:
            data = r.json()
            models = [m.get("name") for m in (data.get("models") or []) if m.get("name")]
    except Exception:
        pass
    return {
        "gguf_available": gguf_available,
        "gguf_path": gguf_path,
        "ollama_host": OLLAMA_HOST,
        "ollama_model": _ollama_model,
        "ollama_models": models,
    }


@app.get("/llm/models")
def llm_models() -> Dict[str, Any]:
    try:
        r = requests.get(f"{OLLAMA_HOST}/api/tags", timeout=10)
        if r.ok:
            data = r.json()
            models = [m.get("name") for m in (data.get("models") or []) if m.get("name")]
            return {"models": models}
    except Exception:
        pass
    return {"models": []}


@app.post("/llm/select")
def llm_select(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    global _ollama_model
    backend = str(payload.get("backend") or "").strip().lower()  # "ollama" or "gguf"
    if backend == "ollama":
        name = (payload.get("model") or "").strip()
        if not name:
            return {"error": "missing_model"}
        _ollama_model = name
        return {"status": "ok", "backend": "ollama", "model": _ollama_model}
    if backend == "gguf":
        path = (payload.get("path") or "").strip()
        if path:
            os.environ["LLM_MODEL_PATH"] = path
        return {"status": "ok", "backend": "gguf", "path": os.environ.get("LLM_MODEL_PATH", LLM_MODEL_PATH)}
    return {"error": "invalid_backend"}


@app.get("/ingest/jobs/{job_id}")
def ingest_job_status(job_id: str) -> Dict[str, Any]:
    job = INGEST_JOBS.get(job_id)
    if not job:
        return {"error": "not_found"}
    return job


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

    def _strip_frontmatter_and_json(txt: str) -> str:
        try:
            # YAML frontmatter at top
            lines = txt.splitlines()
            if len(lines) >= 3 and lines[0].strip() == "---":
                i = 1
                while i < len(lines) and lines[i].strip() != "---":
                    i += 1
                if i < len(lines):
                    txt = "\n".join(lines[i + 1 :])
            # Leading JSON object block
            m = re.match(r"^\s*(\{[\s\S]{0,2000}?\})\s*", txt)
            if m:
                try:
                    json.loads(m.group(1))
                    txt = txt[m.end() :]
                except Exception:
                    pass
            return txt.lstrip()
        except Exception:
            return txt

    results = []
    for doc, meta, _id in zip(docs, metadatas, ids):
        abs_path = meta.get("abs_path") or ""
        rel_path = meta.get("rel_path") or ""
        results.append(
            {
                "text": _strip_frontmatter_and_json(doc or ""),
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
    """Return the first heading or first non-empty line AFTER frontmatter."""
    try:
        fm, body = _extract_frontmatter(markdown_text)
        text = body or markdown_text
    except Exception:
        text = markdown_text
    for line in text.splitlines():
        raw = line.strip()
        if not raw:
            continue
        m = re.match(r"^#{1,6}\s+(.*)$", raw)
        if m:
            return m.group(1).strip()
        # skip standalone frontmatter delimiters just in case
        if raw == "---":
            continue
        return raw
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


# -------------- Upload Markdown ingestion --------------

def _slugify(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9\-\_ ]+", "", value)
    value = re.sub(r"\s+", "-", value)
    return value or "untitled"


def _hash_text(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:10]


def _extract_frontmatter(text: str) -> Tuple[Dict[str, Any], str]:
    lines = text.splitlines()
    if len(lines) >= 3 and lines[0].strip() == "---":
        try:
            end = 1
            while end < len(lines) and lines[end].strip() != "---":
                end += 1
            raw = "\n".join(lines[1:end])
            data: Dict[str, Any] = {}
            for ln in raw.splitlines():
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    data[k.strip()] = v.strip()
            rest = "\n".join(lines[end + 1 :])
            return data, rest
        except Exception:
            return {}, text
    return {}, text


def _compose_frontmatter(data: Dict[str, Any]) -> str:
    try:
        return "---\n" + json.dumps(data, indent=2) + "\n---\n\n"
    except Exception:
        lines = ["---"] + [f"{k}: {v}" for k, v in data.items()] + ["---", ""]
        return "\n".join(lines)


def _auto_tags_for(text: str) -> List[str]:
    # Pre-clean obvious noise
    snippet = re.sub(r"https?://\S+", "", text)
    snippet = re.sub(r"\(Location\s*\d+\)", "", snippet, flags=re.IGNORECASE)
    prefix = (PROMPTS.get("auto_tags") or "").strip()
    prompt = (
        (prefix + "\n\n" if prefix else "") +
        "You generate compact topical tags for search.\n"
        "Rules: 3–6 tags; 1–3 words; lowercase; noun/noun-phrase; no verbs; no filler words; no punctuation.\n"
        "Prefer themes/domains (e.g., strategy, leadership, statecraft, governance, incentives, risk).\n"
        "Return ONLY JSON array of strings.\n\n"
        f"Text:\n{snippet[:1200]}"
    )
    raw = call_local_llm(prompt) or "[]"
    stopwords = {
        "the","a","an","and","or","of","to","in","for","with","on","at","by","be","is","are","was","were","it","its","this","that","these","those","as","from","than","then","but","not","no","can","may","must","have","has","had","do","does","did","their","them","they","we","you","i","let","note","either","men","will","should","could","would","therefore","thus"
    }
    try:
        tags = json.loads(raw)
        if not isinstance(tags, list):
            return []
        cleaned: List[str] = []
        for t in tags:
            s = str(t).strip().lower()
            s = re.sub(r"[^a-z\s]", "", s)
            s = re.sub(r"\s+", " ", s).strip()
            if not s:
                continue
            tokens = [tok for tok in s.split(" ") if tok and tok not in stopwords]
            if not tokens:
                continue
            s2 = " ".join(tokens)
            if len(s2) < 2 and s2 != "ai":
                continue
            cleaned.append(s2)
        # de-dup preserve order, cap 6
        seen: Set[str] = set()
        result: List[str] = []
        for t in cleaned:
            if t not in seen:
                seen.add(t)
                result.append(t)
        return result[:6]
    except Exception:
        return []


def _compose_yaml_frontmatter(data: Dict[str, Any]) -> str:
    # Minimal YAML emitter for simple scalars/lists
    def _yaml_val(v: Any) -> str:
        if isinstance(v, list):
            return "[" + ", ".join(str(x) for x in v) + "]"
        v_str = str(v)
        if any(ch in v_str for ch in [":", "-", "#", "\n"]):
            return '"' + v_str.replace('"', '\\"') + '"'
        return v_str
    lines = ["---"]
    for k, v in data.items():
        lines.append(f"{k}: {_yaml_val(v)}")
    lines.append("---")
    lines.append("")
    return "\n".join(lines)


def _list_people() -> List[str]:
    people_dir = VAULT_PATH / "People"
    if not people_dir.exists():
        return []
    names: List[str] = []
    for p in people_dir.glob("*.md"):
        try:
            nm = p.stem.replace("_", " ")
            if nm:
                names.append(nm)
        except Exception:
            continue
    return names


def _people_link_timelines(note_rel: str, note_title: str, created: str, overview: str, content: str) -> None:
    """If content mentions known People names, append a dated link to each person's page.
    Each person file lives in People/<slug>.md. We add under a "Timeline" section:
    - MM/DD/YY — [Title](../<note_rel>): overview
    """
    people_dir = VAULT_PATH / "People"
    if not people_dir.exists():
        return
    known = _list_people()
    if not known:
        return
    text = f"{note_title}\n\n{content}"[:8000]
    # Ask LLM which names are present from the known list
    prompt = (
        "From the provided list of names, return JSON array of those clearly mentioned in the text.\n"
        "Return ONLY JSON array of exact names from the list.\n\n"
        f"Names: {json.dumps(known)}\n\nText:\n{text}"
    )
    raw = call_local_llm(prompt) or "[]"
    try:
        names = json.loads(raw)
        if not isinstance(names, list):
            names = []
    except Exception:
        names = []
    for nm in names:
        try:
            s = str(nm).strip()
            if not s:
                continue
            slug = _slugify(s)
            pf = people_dir / f"{slug}.md"
            # Ensure person file exists
            if not pf.exists():
                front = {"title": s, "type": "person", "created": datetime.now().strftime("%m/%d/%y")}
                pf.write_text(_compose_yaml_frontmatter(front) + f"# {s}\n\n## Timeline\n\n", encoding="utf-8")
            txt = pf.read_text(encoding="utf-8", errors="ignore")
            link = f"../{note_rel}"
            entry = f"- {created} — [{note_title}]({link}){(': ' + overview) if overview else ''}"
            if "\n## Timeline" in txt:
                parts = txt.split("\n## Timeline", 1)
                head = parts[0]
                tail = parts[1]
                if entry not in tail:
                    if not tail.strip().startswith("\n"):
                        tail = "\n" + tail
                    tail = "\n## Timeline\n\n" + entry + "\n" + tail
                    pf.write_text(head + tail, encoding="utf-8")
            else:
                pf.write_text(txt.rstrip() + "\n\n## Timeline\n\n" + entry + "\n", encoding="utf-8")
        except Exception:
            continue


def _llm_meeting_analysis(text: str, meeting_title: str, known_people: List[str]) -> Dict[str, Any]:
    """Ask the LLM to analyze a meeting transcript and return structured JSON.
    Returns keys: executive_summary, themes, keywords, sections[{title, summary}],
    todos[{text, assignees[], due?}], people[{name, summary, actions[]}].
    """
    prefix = (PROMPTS.get("meeting_analysis") or "").strip()
    prompt = (
        (prefix + "\n\n" if prefix else "") +
        "Analyze the meeting transcript and return ONLY JSON with this shape. Aim for product-quality output.\n\n"
        "Fields: {\n"
        "  \"executive_summary\": string (130-180 words, crisp, leadership-ready),\n"
        "  \"themes\": [string] (3-6),\n"
        "  \"keywords\": [string] (5-12),\n"
        "  \"sections\": [{\n"
        "     \"title\": string (3-8 words, no generic words like 'remarks'/'discussion'),\n"
        "     \"summary\": string (2-4 sentences; why it matters)\n"
        "  }] (5-9 items),\n"
        "  \"todos\": [{\n"
        "     \"text\": string (actionable),\n"
        "     \"assignees\": [string],\n"
        "     \"due\": string optional\n"
        "  }],\n"
        "  \"people\": [{\n"
        "     \"name\": string (normalize full name if possible),\n"
        "     \"summary\": string (1-2 sentences on contributions/stance),\n"
        "     \"actions\": [string] (action items for this person)\n"
        "  }]\n"
        "}\n\n"
        "Rules:\n- Use ONLY facts from transcript, no hallucinations.\n- Prefer names from the provided list but include others if clearly present.\n- Titles must be specific and useful.\n- Keep todos concrete.\n\n"
        f"Meeting: {meeting_title}\n"
        f"Known people (may be empty): {json.dumps(known_people)}\n\n"
        f"Transcript (truncated):\n{text[:7000]}\n"
    )
    raw = call_local_llm(prompt, max_tokens=min(1200, LLM_MAX_TOKENS)) or "{}"
    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {
        "executive_summary": "",
        "themes": [],
        "keywords": [],
        "sections": [],
        "todos": [],
        "people": [],
    }


def _ensure_exec_summary(text: str, meeting_title: str, current: str) -> str:
    if current and len(current.split()) >= 30:
        return current
    prompt = (
        "Write a 130-180 word executive summary for this meeting. No fluff; clear, leader-ready. Plain text.\n\n"
        f"Meeting: {meeting_title}\n\nTranscript (truncated):\n{text[:6000]}\n"
    )
    return (call_local_llm(prompt, max_tokens=220) or current or "").strip()


def _augment_analysis_with_fallback(text: str, meeting_title: str, analysis: Dict[str, Any]) -> Dict[str, Any]:
    # Ensure executive summary
    analysis["executive_summary"] = _ensure_exec_summary(text, meeting_title, analysis.get("executive_summary") or "")

    # Ensure sections count and quality
    sections = analysis.get("sections") or []
    if not isinstance(sections, list):
        sections = []
    if len(sections) < 5:
        prompt = (
            "Return ONLY JSON {\"sections\": [{\"title\": string, \"summary\": string}]} with 5-9 strong, thematic sections.\n"
            "Titles must be 3-8 words, specific, no generic terms. Summaries 2-4 sentences.\n\n"
            f"Meeting: {meeting_title}\n\nTranscript (truncated):\n{text[:7000]}\n"
        )
        raw = call_local_llm(prompt, max_tokens=600) or "{}"
        try:
            data = json.loads(raw)
            secs = data.get("sections")
            if isinstance(secs, list) and secs:
                sections = secs
        except Exception:
            pass
    # sanitize
    cleaned_sections: List[Dict[str, str]] = []
    for s in sections[:9]:
        try:
            t = str(s.get("title") or "").strip()
            summ = str(s.get("summary") or "").strip()
            if not t:
                continue
            cleaned_sections.append({"title": t, "summary": summ})
        except Exception:
            continue
    analysis["sections"] = cleaned_sections

    # Merge todos with fallback extraction
    todos_llm = analysis.get("todos") or []
    if not isinstance(todos_llm, list):
        todos_llm = []
    candidate_names = _extract_possible_names(text, _list_people())
    todos_fb = _extract_todos_fallback(text, candidate_names)
    merged: List[Dict[str, Any]] = []
    seen: Set[str] = set()
    for td in (todos_llm + todos_fb):
        try:
            txt = str(td.get("text") or "").strip()
            if not txt:
                continue
            key = txt.lower()
            if key in seen:
                continue
            seen.add(key)
            merged.append({
                "text": txt,
                "assignees": [str(a).strip() for a in (td.get("assignees") or []) if str(a).strip()],
                "due": str(td.get("due") or "").strip(),
            })
        except Exception:
            continue
    analysis["todos"] = merged

    # Ensure people include detected speakers; fill missing summaries/actions via LLM
    people = analysis.get("people") or []
    if not isinstance(people, list):
        people = []
    speaker_names = _collect_speaker_names(text)
    known = {str((p.get("name") or "")).strip(): p for p in people if isinstance(p, dict)}
    for nm in speaker_names:
        if nm not in known:
            known[nm] = {"name": nm, "summary": "", "actions": []}
    # Ask LLM to produce short per-person summaries/actions if empty
    for nm, rec in list(known.items()):
        if rec.get("summary"):
            continue
        prompt = (
            "Given a meeting transcript, provide a 1-2 sentence factual summary of this person's contributions/stance,"
            " and list up to 3 action items (strings). Return ONLY JSON {\"summary\": string, \"actions\": [string]}.\n\n"
            f"Person: {nm}\nMeeting: {meeting_title}\n\nTranscript (truncated):\n{text[:6000]}\n"
        )
        raw = call_local_llm(prompt, max_tokens=250) or "{}"
        try:
            data = json.loads(raw)
            summ = str(data.get("summary") or rec.get("summary") or "").strip()
            acts = data.get("actions") or []
            if isinstance(acts, list):
                acts = [str(a).strip() for a in acts if str(a).strip()]
            else:
                acts = []
            rec["summary"] = summ
            rec["actions"] = acts
        except Exception:
            pass
    analysis["people"] = list(known.values())
    return analysis


def _extract_possible_names(text: str, known_people: List[str]) -> List[str]:
    names: Set[str] = set()
    for nm in known_people:
        if nm and re.search(rf"\b{re.escape(nm)}\b", text):
            names.add(nm)
    # Capture First Last forms
    for m in re.finditer(r"\b([A-Z][a-z]+\s+[A-Z][a-z]+)\b", text):
        names.add(m.group(1))
    # Capture single-name speakers like "Emil: ..."
    for m in re.finditer(r"^([A-Z][a-z]{2,})\s*:\s+", text, re.MULTILINE):
        names.add(m.group(1))
    return sorted(names)


def _extract_todos_fallback(text: str, candidate_names: List[str]) -> List[Dict[str, Any]]:
    todos: List[Dict[str, Any]] = []
    for ln in text.splitlines():
        s = ln.strip()
        if not s:
            continue
        if re.match(r"^-\s*\[\s*\]\s+", s) or s.lower().startswith("todo:") or s.lower().startswith("action:"):
            body = re.sub(r"^-\s*\[\s*\]\s+", "", s, count=1)
            body = re.sub(r"^(?i)(todo:|action:)\s*", "", body)
            assignees = [nm for nm in candidate_names if re.search(rf"\b{re.escape(nm)}\b", body)]
            m = re.search(r"\b(?:due|by)\s*:?\s*([A-Za-z]+\s+\d{1,2}|\d{1,2}/\d{1,2}/\d{2,4})\b", body)
            due = m.group(1) if m else ""
            todos.append({"text": body.strip(), "assignees": assignees, "due": due})
    return todos


def _split_meeting_speakers(text: str) -> List[Tuple[str, str]]:
    sections: List[Tuple[str, str]] = []
    buf: List[str] = []
    current: Optional[str] = None
    for ln in text.splitlines():
        m = re.match(r"^([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)?)\s*:\s+(.*)$", ln.strip())
        if m:
            if current is not None:
                sections.append((current + ": remarks", "\n".join(buf).strip()))
            current = m.group(1)
            buf = [m.group(2)]
        else:
            buf.append(ln)
    if current is not None:
        sections.append((current + ": remarks", "\n".join(buf).strip()))
    return [(t, b) for t, b in sections if b.strip()]


def _collect_speaker_names(text: str) -> List[str]:
    seen: Set[str] = set()
    for ln in text.splitlines():
        m = re.match(r"^([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)?)\s*:\s+", ln.strip())
        if m:
            seen.add(m.group(1))
    return sorted(seen)


def _llm_section_title(meeting_title: str, section_text: str) -> Optional[str]:
    """Generate a short, useful section title for meeting content."""
    prefix = (PROMPTS.get("section_title") or "").strip()
    prompt = (
        (prefix + "\n\n" if prefix else "") +
        "Return JSON {\"title\": \"...\"} with a 3–8 word, descriptive, useful title for this meeting section.\n"
        "Avoid generic words like 'remarks', 'discussion', 'screen sharing'. No dates or hashes.\n\n"
        f"Meeting: {meeting_title}\n\nSection:\n{section_text[:1200]}"
    )
    raw = call_local_llm(prompt) or "{}"
    try:
        data = json.loads(raw)
        t = str(data.get("title", "")).strip()
        return t or None
    except Exception:
        return None


def _people_apply_meeting(meeting_rel: str, meeting_title: str, created: str, analysis: Dict[str, Any]) -> None:
    """Create/update People pages from meeting analysis results."""
    people_dir = VAULT_PATH / "People"
    people_dir.mkdir(parents=True, exist_ok=True)
    people: List[Dict[str, Any]] = analysis.get("people") or []
    for p in people:
        try:
            name = str(p.get("name") or "").strip()
            if not name:
                continue
            slug = _slugify(name)
            pf = people_dir / f"{slug}.md"
            if not pf.exists():
                front = {"title": name, "type": "person", "created": datetime.now().strftime("%m/%d/%y")}
                pf.write_text(_compose_yaml_frontmatter(front) + f"# {name}\n\n## Profile\n\n## Timeline\n\n", encoding="utf-8")
            txt = pf.read_text(encoding="utf-8", errors="ignore")
            link = f"../{meeting_rel}"
            entry_lines = [f"- {created} — [{meeting_title}]({link})"]
            summary = str(p.get("summary") or "").strip()
            if summary:
                entry_lines.append(f"  - Summary: {summary}")
            actions = p.get("actions") or []
            for a in actions:
                a_txt = str(a).strip()
                if a_txt:
                    entry_lines.append(f"  - Action: {a_txt}")
            entry = "\n".join(entry_lines)
            if "\n## Timeline" in txt:
                head, tail = txt.split("\n## Timeline", 1)
                if entry not in tail:
                    pf.write_text(head + "\n## Timeline\n\n" + entry + "\n" + tail, encoding="utf-8")
            else:
                pf.write_text(txt.rstrip() + "\n\n## Timeline\n\n" + entry + "\n", encoding="utf-8")
        except Exception:
            continue


def _parse_book_md(text: str) -> Tuple[Optional[str], Dict[str, str], List[Dict[str, Any]]]:
    """Extracts (book_title, metadata, highlights[]) from a Books-format markdown.
    Highlights entries contain { content: str, inline_tags: List[str] }.
    """
    lines = text.splitlines()
    book_title: Optional[str] = None
    meta: Dict[str, str] = {}
    highlights: List[Dict[str, Any]] = []

    # H1 as book title
    for ln in lines:
        m = re.match(r"^#\s+(.*)$", ln.strip())
        if m:
            book_title = m.group(1).strip()
            break

    # Find sections
    def find_section_idx(title: str) -> Optional[int]:
        for i, ln in enumerate(lines):
            if re.match(rf"^###\s*{re.escape(title)}\s*$", ln.strip(), re.IGNORECASE):
                return i
        return None

    i_meta = find_section_idx("Metadata")
    i_high = find_section_idx("Highlights")

    # Parse simple key: value pairs under Metadata until next ### or EOF
    if i_meta is not None:
        j = i_meta + 1
        while j < len(lines) and not re.match(r"^###\s+", lines[j]):
            ln = lines[j].strip()
            if ":" in ln:
                k, v = ln.split(":", 1)
                meta[k.strip().lower()] = v.strip()
            j += 1

    # Parse top-level bullets under Highlights; capture subsequent indented lines with the bullet
    if i_high is not None:
        j = i_high + 1
        cur: List[str] = []
        while j < len(lines) and not re.match(r"^###\s+", lines[j]):
            s = lines[j].rstrip()
            if re.match(r"^\-\s+", s):
                if cur:
                    highlights.append({"raw": "\n".join(cur).strip()})
                    cur = []
                cur.append(s)
            else:
                if cur:
                    cur.append(s)
            j += 1
        if cur:
            highlights.append({"raw": "\n".join(cur).strip()})

    # Extract inline tag bullets that look like "- **Tags:** #a, #b"
    for h in highlights:
        raw = h.get("raw", "")
        lines_h = raw.splitlines()
        inline_tags: List[str] = []
        body_lines: List[str] = []
        for ln in lines_h:
            m = re.match(r"^\-\s*\*\*Tags:\*\*\s*(.+)$", ln.strip(), re.IGNORECASE)
            if m:
                tag_str = m.group(1)
                inline_tags += [t.strip().lstrip('#').lower() for t in re.split(r"[,\s]+", tag_str) if t.strip()]
            else:
                body_lines.append(ln)
        content = "\n".join(body_lines).strip()
        # Remove leading dash from first line
        if content.startswith("- "):
            content = content[2:].strip()
        h["content"] = content
        h["inline_tags"] = sorted(set(inline_tags))

    # Filter valid highlights
    highlights = [
        {"content": h.get("content", ""), "inline_tags": h.get("inline_tags", [])}
        for h in highlights
        if h.get("content")
    ]

    return book_title, meta, highlights


def _existing_hashes_in_dir(dir_path: pathlib.Path) -> Set[str]:
    hashes: Set[str] = set()
    if not dir_path.exists():
        return hashes
    fm_re = re.compile(r"content_hash:\s*([a-f0-9]{8,40})", re.IGNORECASE)
    for p in dir_path.glob("*.md"):
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            m = fm_re.search(txt)
            if m:
                hashes.add(m.group(1))
        except Exception:
            continue
    return hashes


def _llm_title_for(bullet: str, book_title: str) -> str:
    prompt = (
        "Generate a short 4–10 word title for this book highlight. "
        "Return only JSON like {\"title\": \"...\"}. Avoid quotes in the title itself.\n\n"
        f"Book: {book_title}\n\nHighlight:\n{bullet[:800]}"
    )
    raw = call_local_llm(prompt) or "{}"
    try:
        data = json.loads(raw)
        t = str(data.get("title", "")).strip()
        if t:
            return t
    except Exception:
        pass
    return _first_words(bullet, 8)


def _llm_overview_for(bullet: str, book_title: str) -> str:
    prefix = (PROMPTS.get("overview") or "").strip()
    prompt = (
        (prefix + "\n\n" if prefix else "") +
        "Write 1–2 sentences summarizing the core insight of this book highlight. "
        "Be connective and succinct; do not repeat the text verbatim. Plain text only.\n\n"
        f"Book: {book_title}\n\nHighlight:\n{bullet[:1200]}"
    )
    return (call_local_llm(prompt) or "").strip()


def _split_markdown_sections(text: str) -> List[Tuple[str, str]]:
    # Split by H2/H3 headings; keep heading text as title
    lines = text.splitlines()
    sections: List[Tuple[str, str]] = []
    current_title: Optional[str] = None
    buf: List[str] = []
    for ln in lines:
        if ln.startswith("## ") or ln.startswith("### "):
            # flush previous
            if current_title is not None:
                sections.append((current_title.strip() or "Untitled", "\n".join(buf).strip()))
            current_title = ln.lstrip("#").strip()
            buf = []
        else:
            buf.append(ln)
    if current_title is not None:
        sections.append((current_title.strip() or "Untitled", "\n".join(buf).strip()))
    # Fallback: no sections detected → single section from whole text
    if not sections:
        # Try Readwise-style "# Highlights" bulleted exports → split each top-level bullet
        highlights = _split_bulleted_highlights(text)
        if highlights:
            return highlights
        title = extract_title(text)
        sections = [(title, text)]
    return sections


def _first_words(s: str, n: int = 10) -> str:
    tokens = re.sub(r"\s+", " ", re.sub(r"[\*`_\[\]()<>#]", "", s)).strip().split(" ")
    return " ".join(tokens[:n]) or "Untitled"


def _split_bulleted_highlights(text: str) -> List[Tuple[str, str]]:
    lines = text.splitlines()
    in_high = False
    items: List[str] = []
    cur: List[str] = []
    for ln in lines:
        s = ln.rstrip()
        if not in_high:
            if re.match(r"^#\s*Highlights\s*$", s, re.IGNORECASE):
                in_high = True
            continue
        # End highlights at next top-level H1
        if re.match(r"^#\s+", s):
            if cur:
                items.append("\n".join(cur).strip())
                cur = []
            break
        if re.match(r"^\-\s+", s):  # new top-level bullet
            if cur:
                items.append("\n".join(cur).strip())
                cur = []
            cur.append(s)
        else:
            if cur:
                cur.append(s)
    if cur:
        items.append("\n".join(cur).strip())

    # If not found under a Highlights header, try splitting whole doc by top-level bullets
    if not items:
        cur = []
        for ln in lines:
            s = ln.rstrip()
            if re.match(r"^\-\s+", s):
                if cur:
                    items.append("\n".join(cur).strip())
                    cur = []
                cur.append(s)
            else:
                if cur:
                    cur.append(s)
        if cur:
            items.append("\n".join(cur).strip())

    results: List[Tuple[str, str]] = []
    for i, item in enumerate(items):
        # Derive a readable title from the first bullet line
        first_line = item.splitlines()[0] if item else ""
        first_line = re.sub(r"^\-\s+", "", first_line).strip()
        title = _first_words(first_line or f"Highlight {i+1}")
        results.append((title, item))
    # Only treat as sections if there are at least 2 items
    return results if len(results) >= 2 else []

def _classify_folder_with_llm(text: str) -> Optional[str]:
    """Return a top-level vault folder suggestion using the local LLM.
    Must be one of: Inbox, Books, Notes, Projects, People, Media, Daily, Meetings.
    """
    prefix = (PROMPTS.get("classify") or "").strip()
    prompt = (
        (prefix + "\n\n" if prefix else "") +
        "Pick exactly one category for the following Markdown. "
        "Allowed categories: Inbox, Books, Notes, Projects, People, Media, Daily, Meetings.\n"
        "Return only JSON like {\"folder\": \"Books\"}. No prose.\n\n"
        f"Text:\n{text[:2000]}"
    )
    raw = call_local_llm(prompt) or "{}"
    try:
        data = json.loads(raw)
        folder = str(data.get("folder", "")).strip()
        allowed = {"Inbox", "Books", "Notes", "Projects", "People", "Media", "Daily", "Meetings"}
        if folder in allowed:
            return folder
    except Exception:
        pass
    return None


# -------------- Core ingest helper (used by sync + async) --------------

def _ingest_from_texts(file_texts: List[Tuple[str, str]]) -> Tuple[int, List[str]]:
    processed: List[str] = []
    created_count = 0
    for _filename, raw_text in file_texts:
        try:
            fm, body = _extract_frontmatter(raw_text)
            title = extract_title(body or raw_text)
            found_tags: List[str] = []
            if isinstance(fm.get("tags"), list):
                found_tags = [str(t).strip().lower() for t in fm["tags"] if str(t).strip()]
            elif isinstance(fm.get("tags"), str):
                found_tags = [t.strip().lower() for t in fm["tags"].split(",") if t.strip()]
            auto_tags = _auto_tags_for(body or raw_text)
            tags = sorted({*found_tags, *auto_tags})[:10]

            # Detect Books format and split bullets under Highlights into LLM-titled notes
            book_title, meta_info, hi_items = _parse_book_md(body or raw_text)
            is_books = book_title is not None and len(hi_items) >= 1

            # Detect Meetings transcript by heuristic; prefer LLM classification fallback
            def _maybe_meeting_title(t: str) -> Optional[str]:
                # Try to extract a nice title like "Community Meeting - August 07"
                # Look for date-like tokens and a meeting keyword near top
                head = (t or "").splitlines()[:30]
                head_text = "\n".join(head)
                # explicit title line first
                m = re.search(r"^(?:#\s+)?(.{3,80}?(?:Meeting|Standup|Review|Kickoff|All-Hands).{0,80})$", head_text, re.IGNORECASE | re.MULTILINE)
                base = m.group(1).strip() if m else None
                # date like August 07 or 08/07/25
                md = re.search(r"((January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2})|\b(\d{1,2}/\d{1,2}/\d{2,4})\b", head_text)
                if not base and md:
                    base = "Meeting"
                if base and md:
                    date_str = md.group(0)
                    # normalize to Month DD if possible
                    try:
                        if "/" in date_str:
                            # mm/dd[/yy]
                            parts = date_str.split("/")
                            m_i = int(parts[0])
                            d_i = int(parts[1])
                            month_names = ["January","February","March","April","May","June","July","August","September","October","November","December"]
                            nice_date = f"{month_names[m_i-1]} {d_i:02d}"
                        else:
                            nice_date = date_str
                    except Exception:
                        nice_date = date_str
                    return f"{base} - {nice_date}".replace("  ", " ").strip(" -")
                return base

            # Auto-placement: Books format stays Books; else if looks like meeting → Meetings; otherwise ask LLM
            chosen_folder = "Notes"
            meeting_title: Optional[str] = None
            if is_books:
                chosen_folder = "Books"
            else:
                mt = _maybe_meeting_title(body or raw_text)
                if mt:
                    chosen_folder = "Meetings"
                    meeting_title = mt
                else:
                    chosen_folder = _classify_folder_with_llm(body or raw_text) or "Notes"

            folder_name = sanitize_filename(book_title or meeting_title or title) or "Untitled"
            base_dir = (VAULT_PATH / chosen_folder / folder_name).resolve()
            base_dir.mkdir(parents=True, exist_ok=True)
            created_date = datetime.now().strftime("%m/%d/%y")

            # index.md path for books (we rebuild after creating notes)
            if is_books:
                index_md = base_dir / "index.md"

            existing_hashes = _existing_hashes_in_dir(base_dir)
            if is_books:
                for item in hi_items:
                    bullet = item["content"]
                    inline_tags = item.get("inline_tags", [])
                    content_hash = _hash_text(bullet)
                    if content_hash in existing_hashes:
                        continue
                    note_title = _llm_title_for(bullet, book_title or folder_name)
                    title_slug = _slugify(note_title)
                    gen_tags = _auto_tags_for(bullet)
                    merged_tags = sorted({*(t.lower() for t in inline_tags), *(t.lower() for t in gen_tags)})[:10]
                    overview = _llm_overview_for(bullet, book_title or folder_name)
                    front = {
                        "source_title": book_title or folder_name,
                        "author": meta_info.get("author", ""),
                        "category": meta_info.get("category", ""),
                        "tags": merged_tags,
                        "created": created_date,
                        "type": "highlight",
                        "overview": overview,
                        "content_hash": content_hash,
                    }
                    out_path = base_dir / f"{title_slug}.md"
                    if out_path.exists():
                        out_path = base_dir / f"{title_slug}-{content_hash[:6]}.md"
                    content_md = _compose_yaml_frontmatter(front) + f"# {note_title}\n\n" + bullet.strip() + "\n"
                    out_path.write_text(content_md, encoding="utf-8")
                    created_count += 1
                    processed.append(f"{chosen_folder}/{folder_name}/{out_path.name}")
                # Rebuild a clean index.md with Metadata and a Notes section
                try:
                    note_files = [p for p in sorted(base_dir.glob("*.md")) if p.name != "index.md"]
                    notes_lines: List[str] = []
                    for p in note_files:
                        try:
                            txtp = p.read_text(encoding="utf-8", errors="ignore")
                            tt = extract_title(txtp)
                        except Exception:
                            tt = p.stem
                        notes_lines.append(f"- [{tt}](./{p.name})")
                    front_idx = {
                        "title": book_title,
                        "source": "upload",
                        "tags": tags,
                        "created": created_date,
                        "type": "book",
                    }
                    idx_lines = [
                        _compose_yaml_frontmatter(front_idx),
                        f"# {book_title}",
                        "",
                    ]
                    if meta_info:
                        idx_lines += ["## Metadata"]
                        for k, v in meta_info.items():
                            idx_lines.append(f"- {k.title()}: {v}")
                        idx_lines.append("")
                    if notes_lines:
                        idx_lines += ["## Notes"] + notes_lines + [""]
                    index_md.write_text("\n".join(idx_lines), encoding="utf-8")
                except Exception:
                    pass
            else:
                # Section-based split for Meetings/Notes; for Meetings also build an index with links
                parts = _split_markdown_sections(body or raw_text)
                date_for_name = datetime.now().strftime("%m%d%y")
                meeting_links: List[str] = []
                meeting_analysis: Optional[Dict[str, Any]] = None
                if chosen_folder == "Meetings":
                    # Deep meeting analysis before saving sections
                    meeting_analysis = _llm_meeting_analysis(body or raw_text, meeting_title or folder_name, _list_people())
                    meeting_analysis = _augment_analysis_with_fallback(body or raw_text, meeting_title or folder_name, meeting_analysis)
                    # If no sections detected, split by speaker remarks as a fallback
                    if parts and len(parts) <= 1:
                        speaker_parts = _split_meeting_speakers(body or raw_text)
                        if len(speaker_parts) >= 2:
                            parts = speaker_parts
                for sect_title, sect_body in parts:
                    content_body = sect_body.strip()
                    if not content_body:
                        continue
                    h = _hash_text(content_body)
                    # Improve section titles for meetings
                    if chosen_folder == "Meetings":
                        better = _llm_section_title(meeting_title or folder_name, content_body)
                        if better:
                            sect_title = better
                    slug = _slugify(sect_title) or "note"
                    # Use clean filename: <slug>.md; if collision, append short hash
                    out_name = f"{slug}.md"
                    out_path = base_dir / out_name
                    if out_path.exists():
                        out_name = f"{slug}-{h[:6]}.md"
                        out_path = base_dir / out_name
                    # Overview for smarter context
                    overview = _llm_overview_for(content_body, (book_title or meeting_title or folder_name)) if USE_LOCAL_LLM else ""
                    front = {"title": sect_title, "source": "upload", "tags": tags, "created": created_date, "overview": overview}
                    content = _compose_frontmatter(front) + f"# {sect_title}\n\n" + content_body + "\n"
                    out_path.write_text(content, encoding="utf-8")
                    created_count += 1
                    processed.append(f"{chosen_folder}/{folder_name}/{out_name}")
                    if chosen_folder == "Meetings":
                        meeting_links.append(f"- [{sect_title}](./{out_name})")
                    # Link into People timelines if relevant
                    try:
                        _people_link_timelines(
                            note_rel=f"{chosen_folder}/{folder_name}/{out_name}",
                            note_title=sect_title,
                            created=created_date,
                            overview=overview,
                            content=content_body,
                        )
                    except Exception:
                        pass
                # Build Meetings index.md with executive summary, themes, keywords, todos, and links
                if chosen_folder == "Meetings":
                    idx = base_dir / "index.md"
                    # Collect summary bits after augmentation
                    exec_sum = (meeting_analysis or {}).get("executive_summary") or ""
                    themes = (meeting_analysis or {}).get("themes") or []
                    keywords = (meeting_analysis or {}).get("keywords") or []
                    todos = (meeting_analysis or {}).get("todos") or []
                    front_idx = {
                        "title": meeting_title or folder_name,
                        "type": "meeting",
                        "created": created_date,
                        "tags": tags,
                    }
                    lines = [_compose_yaml_frontmatter(front_idx), f"# {meeting_title or folder_name}", ""]
                    if exec_sum:
                        lines += ["## Executive Summary", exec_sum, ""]
                    if themes:
                        lines += ["## Themes"] + [f"- {t}" for t in themes] + [""]
                    if keywords:
                        lines += ["## Keywords"] + [f"`{k}`" for k in keywords] + [""]
                    if todos:
                        lines += ["## Action Items"]
                        for td in todos:
                            text_td = str(td.get("text") or "").strip()
                            assignees = ", ".join([str(a) for a in (td.get("assignees") or []) if str(a).strip()])
                            due = str(td.get("due") or "").strip()
                            meta = []
                            if assignees:
                                meta.append(f"@ {assignees}")
                            if due:
                                meta.append(f"due: {due}")
                            meta_str = (" (" + "; ".join(meta) + ")") if meta else ""
                            lines.append(f"- [ ] {text_td}{meta_str}")
                        lines.append("")
                    if meeting_links:
                        lines += ["## Notes"] + meeting_links + [""]
                    # Build a People section summary from analysis, if available
                    if meeting_analysis:
                        ppl = meeting_analysis.get("people") or []
                        if ppl:
                            lines += ["## People", ""]
                            for p in ppl:
                                try:
                                    nm = str(p.get("name") or "").strip()
                                    summ = str(p.get("summary") or "").strip()
                                    acts = p.get("actions") or []
                                    lines.append(f"### {nm}")
                                    if summ:
                                        lines.append(summ)
                                    for a in acts:
                                        a_txt = str(a).strip()
                                        if a_txt:
                                            lines.append(f"- [ ] {a_txt}")
                                    lines.append("")
                                except Exception:
                                    continue
                    idx.write_text("\n".join(lines), encoding="utf-8")
                    # Update people pages with their summary/actions
                    try:
                        if meeting_analysis:
                            _people_apply_meeting(
                                meeting_rel=f"{chosen_folder}/{folder_name}/index.md",
                                meeting_title=meeting_title or folder_name,
                                created=created_date,
                                analysis=meeting_analysis,
                            )
                        # If LLM didn't return people, still try to infer and add TODO-only timeline entries
                        else:
                            cand_names = _extract_possible_names(body or raw_text, _list_people())
                            if todos and cand_names:
                                pseudo = {"people": [{"name": n, "summary": "", "actions": [t.get("text") for t in todos if n in (t.get("assignees") or [])]} for n in cand_names]}
                                _people_apply_meeting(
                                    meeting_rel=f"{chosen_folder}/{folder_name}/index.md",
                                    meeting_title=meeting_title or folder_name,
                                    created=created_date,
                                    analysis=pseudo,
                                )
                    except Exception:
                        pass
        except Exception:
            continue

    # reindex everything
    try:
        from ingest import main as ingest_main  # type: ignore
        ingest_main()
    except Exception:
        pass

    return created_count, processed

@app.post("/ingest/upload")
async def ingest_upload(request: Request) -> Dict[str, Any]:
    texts: List[Tuple[str, str]] = []
    paste: Optional[str] = None

    # Try to parse multipart/form-data first
    try:
        ctype = request.headers.get("content-type", "").lower()
        if ctype.startswith("multipart/form-data") or ctype.startswith("application/x-www-form-urlencoded"):
            form = await request.form()
            # Collect any file fields (accept any key name)
            # Handle browsers that expose multiple values per key
            try:
                keys = list(form.keys())
                for key in keys:
                    try:
                        values = form.getlist(key)  # type: ignore[attr-defined]
                    except Exception:
                        values = [form.get(key)]
                    for val in values:
                        try:
                            # Treat anything with filename+read as a file
                            if hasattr(val, "filename") and getattr(val, "filename", None) and hasattr(val, "read"):
                                data = await val.read()  # type: ignore[attr-defined]
                                fname = str(getattr(val, "filename", "uploaded.txt"))
                                texts.append((fname, data.decode("utf-8", errors="ignore")))
                        except Exception:
                            continue
            except Exception:
                # Fallback: iterate generic items if getlist not available
                try:
                    for _, val in list(form.items()):
                        try:
                            if hasattr(val, "filename") and getattr(val, "filename", None) and hasattr(val, "read"):
                                data = await val.read()  # type: ignore[attr-defined]
                                fname = str(getattr(val, "filename", "uploaded.txt"))
                                texts.append((fname, data.decode("utf-8", errors="ignore")))
                        except Exception:
                            continue
                except Exception:
                    pass
            # Optional paste field
            pv = form.get("paste")
            if isinstance(pv, str) and pv.strip():
                paste = pv.strip()
    except Exception:
        # Ignore form parsing issues and fall back to JSON/text
        pass

    # Fallbacks for non-multipart callers: accept JSON or plain text
    if not texts and paste is None:
        try:
            ctype = request.headers.get("content-type", "").lower()
            if ctype.startswith("application/json"):
                data = await request.json()
                paste = (data.get("paste") or "").strip() or None
            elif ctype.startswith("text/plain"):
                raw = await request.body()
                paste = raw.decode("utf-8", errors="ignore").strip() or None
        except Exception:
            pass

    if paste and paste.strip():
        texts.append(("pasted.txt", paste))

    if not texts:
        return {"status": "error", "error": "no_input"}
    # Read files now, then ingest on a background thread so UI isn't blocked
    # Filter to markdown-like inputs we can handle
    filtered: List[Tuple[str, str]] = []
    for name, content in texts:
        if not name or not isinstance(content, str):
            continue
        if not name.lower().endswith((".md", ".txt")) and name != "pasted.txt":
            # accept anyway but treat as .txt to avoid rejection
            name = name + ".txt"
        filtered.append((name, content))
    texts = filtered

    job_id = str(uuid.uuid4())
    INGEST_JOBS[job_id] = {"status": "running", "count": 0, "paths": [], "logs": []}
    _job_log(job_id, "accepted")

    def _worker():
        try:
            _job_log(job_id, "classify & analyze…")
            count, paths = _ingest_from_texts(texts)
            _job_log(job_id, f"created {count} notes")
            INGEST_JOBS[job_id].update({"status": "done", "count": count, "paths": paths})
        except Exception as e:
            INGEST_JOBS[job_id].update({"status": "error", "error": str(e)})

    threading.Thread(target=_worker, daemon=True).start()

    return {"status": "accepted", "job_id": job_id}


# -------------- Prompt Management --------------

@app.get("/llm/prompts")
def get_prompts() -> Dict[str, Any]:
    return {"prompts": PROMPTS}


@app.post("/llm/prompts")
def set_prompts(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    try:
        incoming = payload.get("prompts") if isinstance(payload, dict) else None
        if not isinstance(incoming, dict):
            return {"error": "invalid_payload"}
        for k in ["auto_tags", "meeting_analysis", "section_title", "overview", "classify"]:
            if k in incoming and isinstance(incoming[k], str):
                PROMPTS[k] = incoming[k]
        # persist
        PROMPTS_PATH.write_text(json.dumps(PROMPTS, indent=2), encoding="utf-8")
        return {"status": "ok", "prompts": PROMPTS}
    except Exception as e:
        return {"error": str(e)}

# -------------- Sync GitHub --------------

IgnoreDefault: List[str] = [
    ".git",
    "node_modules",
    "dist",
    "build",
    ".venv",
    "__pycache__",
]


def _parse_github_url(repo_url: str) -> Tuple[str, str]:
    parsed = urlparse(repo_url)
    path = parsed.path.strip("/")
    parts = path.split("/")
    if len(parts) < 2:
        raise ValueError("invalid_repo_url")
    owner, repo = parts[0], parts[1].replace(".git", "")
    return owner, repo


def _has_git() -> bool:
    return shutil.which("git") is not None


def _date_mmddyy(dt: Optional[datetime] = None) -> str:
    d = dt or datetime.now()
    return d.strftime("%m/%d/%y")


def _should_ignore(path: pathlib.Path, ignore_patterns: List[str]) -> bool:
    name = path.name
    for patt in ignore_patterns:
        if patt.startswith("*.") and name.endswith(patt[1:]):
            return True
        if patt in str(path):
            return True
    return False


def _git_clone_or_update(repo_url: str, ref: Optional[str], pat: Optional[str], mirror_dir: pathlib.Path) -> Tuple[str, List[str]]:
    messages: List[str] = []
    commit = ""
    env = os.environ.copy()
    url = repo_url
    if pat:
        # inject PAT into URL transiently (not stored)
        try:
            parsed = urlparse(repo_url)
            netloc = f"{pat}@{parsed.netloc}"
            url = parsed._replace(netloc=netloc).geturl()
        except Exception:
            url = repo_url

    if mirror_dir.exists() and (mirror_dir / ".git").is_dir():
        # update
        try:
            subprocess.run(["git", "fetch", "--all", "--prune"], cwd=str(mirror_dir), check=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if ref:
                subprocess.run(["git", "checkout", ref], cwd=str(mirror_dir), check=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                subprocess.run(["git", "pull", "--ff-only"], cwd=str(mirror_dir), check=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            else:
                subprocess.run(["git", "pull", "--ff-only"], cwd=str(mirror_dir), check=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            messages.append("Pulled latest changes")
        except Exception as e:
            messages.append(f"git pull failed; {e}")
    else:
        # fresh clone
        mirror_dir.mkdir(parents=True, exist_ok=True)
        clone_cmd = ["git", "clone", "--depth", "1"]
        if ref:
            clone_cmd += ["--branch", ref]
        clone_cmd += [url, str(mirror_dir)]
        try:
            subprocess.run(clone_cmd, check=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            messages.append("Cloned repository")
        except Exception as e:
            messages.append(f"git clone failed; {e}")

    # commit hash
    try:
        cp = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(mirror_dir), check=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        commit = cp.stdout.decode().strip()
    except Exception:
        commit = ""

    return commit, messages


def _zip_download(repo_url: str, ref: Optional[str], pat: Optional[str], mirror_dir: pathlib.Path) -> Tuple[str, List[str]]:
    messages: List[str] = []
    owner, repo = _parse_github_url(repo_url)
    ref_part = ref or ""
    api_url = f"https://api.github.com/repos/{owner}/{repo}/zipball/{ref_part}" if ref_part else f"https://api.github.com/repos/{owner}/{repo}/zipball"
    req = urllib.request.Request(api_url)
    if pat:
        req.add_header("Authorization", f"token {pat}")
    try:
        with urllib.request.urlopen(req) as resp:
            data = resp.read()
        messages.append("Downloaded zipball")
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            # extract
            mirror_dir.mkdir(parents=True, exist_ok=True)
            zf.extractall(mirror_dir)
        # GitHub creates a single top-level dir
        entries = [p for p in mirror_dir.iterdir() if p.is_dir()]
        commit = ""
        if entries:
            # move contents up to mirror_dir/repo (flatten to mirror_dir directly)
            top = entries[0]
            # attempt to parse commit from folder name owner-repo-<hash>
            parts = top.name.split("-")
            if len(parts) >= 3:
                commit = parts[-1]
            for child in top.iterdir():
                shutil.move(str(child), str(mirror_dir / child.name))
            shutil.rmtree(top)
        return commit, messages
    except Exception as e:
        messages.append(f"zip download failed; {e}")
        return "", messages


def _list_files(root: pathlib.Path, ignore_patterns: List[str]) -> List[pathlib.Path]:
    files: List[pathlib.Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dp = pathlib.Path(dirpath)
        # filter dirs in-place
        dirnames[:] = [d for d in dirnames if not _should_ignore(dp / d, ignore_patterns)]
        for fn in filenames:
            p = dp / fn
            if _should_ignore(p, ignore_patterns):
                continue
            files.append(p)
    return files


def _detect_languages(files: List[pathlib.Path]) -> List[str]:
    ext_map = {
        ".py": "python",
        ".js": "javascript",
        ".ts": "typescript",
        ".tsx": "typescript",
        ".jsx": "javascript",
        ".go": "go",
        ".rs": "rust",
        ".java": "java",
        ".cs": "csharp",
        ".php": "php",
        ".rb": "ruby",
        ".swift": "swift",
        ".kt": "kotlin",
    }
    counts: Dict[str, int] = {}
    for f in files:
        lang = ext_map.get(f.suffix.lower())
        if lang:
            counts[lang] = counts.get(lang, 0) + 1
    langs = sorted(counts.items(), key=lambda x: x[1], reverse=True)
    return [l for l, _ in langs[:3]]


def _build_repo_tree_mermaid(root: pathlib.Path, depth: int, ignore_patterns: List[str], cap: int = 200) -> str:
    # graph TD with directories up to depth
    nodes: List[str] = ["graph TD"]
    index = 0
    def add_node(label: str) -> str:
        nonlocal index
        nid = f"n{index}"
        index += 1
        nodes.append(f"  {nid}[\"{label}\"]")
        return nid
    def walk(dir_path: pathlib.Path, current_depth: int, parent_id: Optional[str]) -> None:
        nonlocal cap
        if cap <= 0:
            return
        label = f"{dir_path.name} ([dir])"
        nid = add_node(label)
        if parent_id:
            nodes.append(f"  {parent_id} --> {nid}")
        if current_depth >= depth:
            return
        try:
            for child in sorted(dir_path.iterdir(), key=lambda p: p.name)[:50]:
                if _should_ignore(child, ignore_patterns):
                    continue
                if child.is_dir():
                    cap -= 1
                    if cap <= 0:
                        break
                    walk(child, current_depth + 1, nid)
                else:
                    cap -= 1
                    if cap <= 0:
                        break
                    fid = add_node(f"{child.name} (file)")
                    nodes.append(f"  {nid} --> {fid}")
        except Exception:
            return
    walk(root, 0, None)
    return "\n".join(nodes)


def _scan_dependencies_mermaid(files: List[pathlib.Path], cap_files: int = 300) -> str:
    # very naive import graph
    nodes: Set[str] = set()
    edges: Set[Tuple[str, str]] = set()
    scanned = 0
    py_import = re.compile(r"^(?:from\s+([\w\.]+)\s+import|import\s+([\w\.]+))")
    js_import1 = re.compile(r"^\s*import\s+.*?\s+from\s+['\"]([^'\"]+)['\"]")
    js_import2 = re.compile(r"^\s*const\s+.*?=\s*require\(['\"]([^'\"]+)['\"]\)")
    for p in files:
        if scanned >= cap_files:
            break
        try:
            if p.suffix.lower() not in {".py", ".js", ".ts", ".tsx"}:
                continue
            text = p.read_text(encoding="utf-8", errors="ignore").splitlines()
        except Exception:
            continue
        src = p.stem
        nodes.add(src)
        scanned += 1
        for line in text[:200]:  # scan first 200 lines
            m = py_import.match(line.strip()) if p.suffix.lower() == ".py" else None
            if m:
                tgt = (m.group(1) or m.group(2) or "").split(".")[0]
                if tgt:
                    edges.add((src, tgt))
                continue
            if p.suffix.lower() in {".js", ".ts", ".tsx"}:
                m1 = js_import1.match(line.strip())
                if m1:
                    tgt = m1.group(1)
                    if tgt:
                        edges.add((src, tgt))
                    continue
                m2 = js_import2.match(line.strip())
                if m2:
                    tgt = m2.group(1)
                    if tgt:
                        edges.add((src, tgt))
                    continue
    lines = ["graph LR"]
    id_map: Dict[str, str] = {}
    for i, n in enumerate(sorted(nodes)):
        nid = f"m{i}"
        id_map[n] = nid
        lines.append(f"  {nid}[\"{n}\"]")
    for a, b in edges:
        a_id = id_map.get(a)
        b_id = id_map.get(b)
        if a_id and b_id:
            lines.append(f"  {a_id} --> {b_id}")
    return "\n".join(lines)


def _detect_api_routes(files: List[pathlib.Path]) -> List[str]:
    routes: Set[str] = set()
    py_route = re.compile(r"@app\.(get|post|put|delete|patch)\(\s*['\"]([^'\"]+)['\"]\)")
    js_route = re.compile(r"app\.(get|post|put|delete|patch)\(\s*['\"]([^'\"]+)['\"]\)")
    for p in files[:500]:
        try:
            text = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if p.suffix.lower() == ".py":
            for m in py_route.finditer(text):
                routes.add(f"{m.group(1).upper()} {m.group(2)}")
        if p.suffix.lower() in {".js", ".ts", ".tsx"}:
            for m in js_route.finditer(text):
                routes.add(f"{m.group(1).upper()} {m.group(2)}")
    return sorted(routes)


@app.post("/sync/github")
def sync_github(payload: Dict[str, Any] = Body(...)) -> Dict[str, Any]:
    repo_url = (payload.get("repo_url") or "").strip()
    if not repo_url:
        return {"error": "missing_repo_url"}
    ref = (payload.get("ref") or "").strip() or None
    pat = (payload.get("pat") or "").strip() or None
    options = payload.get("options") or {}
    llm_summaries = bool(options.get("llm_summaries", True))
    llm_tags = bool(options.get("llm_tags", True))
    mermaid_diagrams = bool(options.get("mermaid_diagrams", True))
    mirror_only = bool(options.get("mirror_only", False))
    ignore_patterns: List[str] = list(options.get("ignore_patterns") or IgnoreDefault)

    try:
        owner, repo = _parse_github_url(repo_url)
    except Exception:
        return {"error": "invalid_repo_url"}

    project_dir = (VAULT_PATH / "Projects" / f"{owner}-{repo}").resolve()
    mirror_dir = project_dir / "repo"
    notes_dir = project_dir / "notes"
    messages: List[str] = []

    # Clone/Update
    commit = ""
    if _has_git():
        c, msgs = _git_clone_or_update(repo_url, ref, pat, mirror_dir)
        commit = c or commit
        messages.extend(msgs)
    if not commit and not mirror_dir.exists():
        c, msgs = _zip_download(repo_url, ref, pat, mirror_dir)
        commit = c or commit
        messages.extend(msgs)

    if not mirror_dir.exists():
        return {"error": "clone_failed", "messages": messages}

    # Analyze
    all_files = _list_files(mirror_dir, ignore_patterns)
    languages = _detect_languages(all_files)

    # Find key files
    readme_rel = None
    license_rel = None
    for cand in ["README.md", "readme.md", "Readme.md"]:
        p = mirror_dir / cand
        if p.exists():
            readme_rel = f"repo/{cand}"
            break
    for cand in ["LICENSE", "LICENSE.md", "License", "license"]:
        p = mirror_dir / cand
        if p.exists():
            license_rel = f"repo/{p.name}"
            break

    # LLM: summary and tags
    summary_md = ""
    tags: List[str] = []
    if llm_summaries or llm_tags:
        readme_excerpt = ""
        try:
            if readme_rel:
                readme_excerpt = (project_dir / readme_rel).read_text(encoding="utf-8", errors="ignore")[:2000]
        except Exception:
            readme_excerpt = ""
        top_dirs = [p.name for p in (mirror_dir.iterdir() if mirror_dir.exists() else []) if p.is_dir()][:6]
        prompt_summary = (
            "You are documenting a local code repository for a personal knowledge vault.\n"
            "Write a concise overview (120–200 words) covering: what it is, main components, how to run (if obvious), and where the key code lives.\n"
            "Keep it factual and local-first. Use short paragraphs or bullets. No fluff.\n\n"
            f"Repo: {owner}/{repo}\n"
            f"Languages/frameworks: {', '.join(languages) or 'unknown'}\n"
            f"Key folders/files: {', '.join(top_dirs)}\n"
            f"README excerpt: {readme_excerpt}\n"
        )
        if llm_summaries:
            summary_md = call_local_llm(prompt_summary) or "This repository contains source code mirrored locally. Key areas include: " + ", ".join(top_dirs)
        if llm_tags:
            prompt_tags = (
                "Return 6–10 short tags (1–3 words, lowercase) capturing language(s), frameworks, domain, and themes.\n"
                "Avoid duplicates and punctuation. Return only a JSON array of strings.\n\n"
                f"Repo: {owner}/{repo}\nLanguages: {', '.join(languages)}\nFolders: {', '.join(top_dirs)}\nREADME: {readme_excerpt}"
            )
            raw = call_local_llm(prompt_tags) or "[]"
            try:
                tags = json.loads(raw)
                if not isinstance(tags, list):
                    tags = []
            except Exception:
                tags = []
    # heuristic tags
    base_tags = set(tags)
    for l in languages:
        base_tags.add(f"language:{l}")
    base_tags.add("github")
    tags = sorted({t.strip().lower() for t in base_tags if isinstance(t, str) and t.strip()})[:10]

    # Mermaid
    mermaid_repo = _build_repo_tree_mermaid(mirror_dir, depth=2, ignore_patterns=ignore_patterns) if mermaid_diagrams else ""
    mermaid_deps = _scan_dependencies_mermaid(all_files) if mermaid_diagrams else ""
    api_routes = _detect_api_routes(all_files)

    # index.md
    project_dir.mkdir(parents=True, exist_ok=True)
    index_md = project_dir / "index.md"
    last_sync = _date_mmddyy()
    fm = {
        "title": f"{owner}/{repo}",
        "type": "project",
        "source": "github",
        "repo_url": repo_url,
        "default_ref": ref or "",
        "commit": commit,
        "last_sync": last_sync,
        "tags": tags,
    }
    lines: List[str] = ["---", json.dumps(fm, indent=2), "---", "", f"# {owner}/{repo}", ""]
    lines += ["## Summary", summary_md or "", ""]
    qlinks: List[str] = ["## Quick Links"]
    if readme_rel:
        qlinks.append(f"- [README]({readme_rel})")
    if license_rel:
        qlinks.append(f"- [License]({license_rel})")
    qlinks.append("- [Source Root](repo/)")
    lines += qlinks + [""]
    if mermaid_repo:
        lines += ["## Repo Map", "```mermaid", mermaid_repo, "```", ""]
    if mermaid_deps:
        lines += ["Dependencies (quick view)", "```mermaid", mermaid_deps, "```", ""]
    if api_routes:
        lines += ["API (detected)"] + [f"\n{r}" for r in api_routes] + [""]
    lines += [f"Last sync: {last_sync}"]
    index_md.write_text("\n".join(lines), encoding="utf-8")
    messages.append("Wrote index.md")

    # Manifest
    manifest = {
        "repo_url": repo_url,
        "ref": ref or "",
        "commit": commit,
        "last_sync": last_sync,
        "options": {
            "llm_summaries": llm_summaries,
            "llm_tags": llm_tags,
            "mermaid_diagrams": mermaid_diagrams,
            "mirror_only": mirror_only,
            "ignore_patterns": ignore_patterns,
        },
    }
    (project_dir / ".alexandria.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    messages.append("Wrote .alexandria.json")

    # Per-folder _index.md (top level)
    if not mirror_only:
        for child in sorted(mirror_dir.iterdir(), key=lambda p: p.name)[:10]:
            if child.is_dir() and not _should_ignore(child, ignore_patterns):
                mini = project_dir / f"{child.name}_index.md"
                mini_tree = _build_repo_tree_mermaid(child, depth=1, ignore_patterns=ignore_patterns, cap=80)
                mini.write_text("\n".join([f"# {child.name}", "", "```mermaid", mini_tree, "```", ""]), encoding="utf-8")

    # Ingest entire vault to include this project
    try:
        from ingest import main as ingest_main  # type: ignore
        ingest_main()
        messages.append("Ingest complete")
    except Exception as e:
        messages.append(f"Ingest failed: {e}")

    return {
        "status": "ok",
        "project_path": str(project_dir.resolve()),
        "manifest_path": str((project_dir / ".alexandria.json").resolve()),
        "index_path": str(index_md.resolve()),
        "commit": commit,
        "last_sync": last_sync,
        "messages": messages,
        "project_rel": f"Projects/{owner}-{repo}/index.md",
    }
