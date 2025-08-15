## Alexandria

**Alexandria** is your private, local-first personal knowledge library — projects, people, notes, code, books, and transcripts — all in a plain Markdown vault, instantly searchable with built-in AI retrieval, connections, and synthesis.

It works offline, integrates directly with Obsidian (or any Markdown editor), and never sends your data to the cloud.

---

## Features

- **Local-first, private by default** — all data stays on your machine, no subscriptions, no lock-in.
- **Plain Markdown vault** — portable and editor-agnostic (Obsidian, Logseq, VS Code, etc.).
- **Embedded AI search** — local embeddings + reranker for fast, relevant answers.
- **Lightweight local LLM (optional)** — `llama-cpp-python` for offline synthesis.
- **Connected notes** — add up to 20 notes to a sticky sidebar; synthesize into a new note.
- **Deep links** — open any result directly in Obsidian via `obsidian://`.

---

## Folder Structure

```plaintext
/AlexandriaVault
  /Inbox/
  /Daily/
  /Notes/
  /People/
  /Projects/
  /Books/
  /Media/
    /img/
    /articles/
    /ocr/
  /Templates/
  /.index/           # embeddings + retrieval cache
```

- **Inbox**: Quick capture (new notes default here).
- **.index**: Local ChromaDB index (auto-generated).

---

## Tech

- **Backend**: FastAPI (Python 3.10+)
- **Vector store**: Chroma (file-backed)
- **Embeddings**: `BAAI/bge-small-en-v1.5`
- **Reranker**: `bge-reranker-base` (planned)
- **Local LLM (optional)**: `llama-cpp-python`
- **Frontend**: Minimal HTML/JS + Tailwind (CDN), Marked, DOMPurify, highlight.js

---

## Getting Started

### 1) Clone
```bash
git clone https://github.com/EmilMrsic/alexandria.git
cd alexandria
```

### 2) Python env and deps
```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
pip install -r requirements.txt
```

Optional local LLM support (already in requirements). If installation is slow on Apple Silicon, it’s normal for `llama-cpp-python`.

### 3) Configure
Create a `.env` (or copy `.env.example`):
```
VAULT_PATH=./AlexandriaVault
CHROMA_DB_PATH=./AlexandriaVault/.index
MODEL_EMBEDDINGS=BAAI/bge-small-en-v1.5
USE_LOCAL_LLM=false
LLM_MODEL_PATH=./models/local-llm.gguf
```
Make sure Obsidian uses `AlexandriaVault` as a vault.

### 4) Ingest (when you have notes)
```bash
python ingest.py
```

### 5) Run
```bash
uvicorn server:app --port 7860
# Open: http://127.0.0.1:7860/
```

---

## Pretty local URL (optional)
Get a clean local domain with HTTPS, e.g. `alexandria.my-library`.

1) Map hostname to localhost:
```bash
echo "127.0.0.1 alexandria.my-library" | sudo tee -a /etc/hosts
```
2) Install and run Caddy as a reverse proxy:
```bash
brew install caddy
sudo caddy start --config ./Caddyfile
# Then open: https://alexandria.my-library
```
`Caddyfile` is included and uses Caddy’s internal CA to issue a trusted local cert.

---

## UI tips
- Search from the centered bar; results render markdown.
- Use “Connect” on results to build a light-green highlighted set in the sticky sidebar.
- “Synthesize” creates a new note (default: `Notes/`), with date header `mm/dd/yy`.
- “New” creates `Inbox/` note, opens directly in Obsidian.

---

## Development
- Server: `uvicorn server:app --reload --port 7860`
- Index: `python ingest.py`
- Env: `.env` values above

---

## License
MIT — see `LICENSE`.

---

Repo: https://github.com/EmilMrsic/alexandria.git
