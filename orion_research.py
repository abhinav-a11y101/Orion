"""Local retrieval with page citations, optional local embedding model, opt-in web research."""
from __future__ import annotations
import math
import os
import re
from collections import Counter
from pathlib import Path
from html import unescape
import requests

STOP = set("a an the of to in on for is are was were and or it this that what how when why where with from".split())
def terms(text):
    return [word for word in re.findall(r"\w+", text.casefold()) if len(word)>2 and word not in STOP]

def relevant_memory(query, memories, limit=4):
    q = set(terms(query))
    if not q:
        return []
    return [m for _, m in sorted(((len(q & set(terms(m))), m) for m in memories), reverse=True)[:limit] if q & set(terms(m))]

def passages(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size > 20*1024*1024:
        return
    try:
        if path.suffix.lower() == ".pdf":
            from pypdf import PdfReader
            pages = [(i+1, page.extract_text() or "") for i, page in enumerate(PdfReader(path).pages[:100])]
        elif path.suffix.lower() in (".txt", ".md"):
            pages = [(None, path.read_text(encoding="utf-8", errors="replace"))]
        else:
            return
        for page, content in pages:
            content = " ".join(content.split())
            for start in range(0, min(len(content), 100000), 850):
                piece = content[start:start+1000]
                if piece:
                    yield (path.name, page, start//850+1, piece)
    except (OSError, ValueError):
        return

def retrieve(question, paths, limit=4, embedder=None):
    rows = [row for path in list(paths)[:30] for row in passages(path)][:1000]
    if not rows:
        return [], "No readable local documents"
    q = terms(question)
    if not q:
        return [], "No searchable terms"
    vectors = [Counter(terms(row[-1])) for row in rows]
    df = Counter(word for doc in vectors for word in doc)
    scores = [sum((1+math.log(doc[w]))*math.log(1+len(rows)/(1+df[w])) for w in set(q) if w in doc) for doc in vectors]
    method = "Keyword retrieval"
    model_path = os.environ.get("ORION_EMBEDDING_MODEL")
    if embedder is None and model_path and Path(model_path).is_dir():
        try:
            from sentence_transformers import SentenceTransformer
            embedder = SentenceTransformer(model_path, local_files_only=True)
        except Exception:
            embedder = None
    if embedder is not None:
        import numpy as np
        embeddings = embedder.encode([question] + [r[-1] for r in rows], normalize_embeddings=True)
        semantic = np.asarray(embeddings[1:]) @ np.asarray(embeddings[0])
        scores = [float(x) for x in semantic]
        method = "Semantic retrieval"
    ranked = sorted(zip(scores, rows), key=lambda x: x[0], reverse=True)
    threshold = 0.15 if method == "Semantic retrieval" else 0
    return [row for score,row in ranked[:limit] if score > threshold], method

def document_context(question, paths, embedder=None):
    rows, method = retrieve(question, paths, embedder=embedder)
    snippets = []
    for i,(name,page,chunk,content) in enumerate(rows,1):
        location = f"page {page}" if page else f"passage {chunk}"
        snippets.append(f"[{i}] {name} ({location})\n{content}")
    return "\n\n".join(snippets) or "No relevant passages found.", method

def web_search(query, key=None):
    """Queries only the configured search provider. Never sends memory/history/files."""
    query = query.strip()[:500]
    if not query:
        raise ValueError("Enter a search query.")
    key = key or os.environ.get("BRAVE_SEARCH_API_KEY")
    if key:
        r = requests.get("https://api.search.brave.com/res/v1/web/search", params={"q":query,"count":5,"safesearch":"strict"},
                         headers={"X-Subscription-Token":key,"Accept":"application/json"}, timeout=15)
        r.raise_for_status()
        items = r.json().get("web",{}).get("results",[])
        return [(x.get("title",""),x.get("url",""),x.get("description","")) for x in items[:5] if str(x.get("url","")).startswith("https://")], "Brave Search"
    r = requests.get("https://en.wikipedia.org/w/api.php", params={"action":"query","list":"search","srsearch":query,"srlimit":4,"format":"json"},
                     headers={"User-Agent":"OrionLocalResearch/1.3 (local educational research tool)"},timeout=15)
    r.raise_for_status()
    return [(x["title"],f"https://en.wikipedia.org/?curid={x['pageid']}",unescape(re.sub(r"<[^>]+>","",x.get("snippet","")))) for x in r.json().get("query",{}).get("search",[])], "Wikipedia search"

def web_context(query):
    rows, provider = web_search(query)
    parts = [f"[{i}] {title}\nURL: {url}\n{description}" for i,(title,url,description) in enumerate(rows,1)]
    return "\n\n".join(parts) or "No results.", provider, rows
