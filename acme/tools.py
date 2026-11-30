"""Acme's systems, as the tools an agent gets.

Raw tools search and read documents. Semantic search ranks paragraphs by
meaning. Map tools walk the links each team wrote.
"""

import json
import math
import re
from pathlib import Path
from typing import TypedDict


class NodeRef(TypedDict):
    name: str
    kind: str
    owner: str


class Link(TypedDict):
    kind: str
    to: str
    written_by: str


class Node(TypedDict):
    name: str
    kind: str
    owner: str
    summary: str
    has_source: bool
    links: list[Link]


class Source(TypedDict):
    name: str
    owner: str
    location: str
    text: str

HERE = Path(__file__).parent


def _load_docs() -> dict[str, dict]:
    docs = {}
    for path in sorted((HERE / "docs").glob("*.md")):
        text = path.read_text()
        _, front, body = text.split("---", 2)
        meta = dict(line.split(": ", 1) for line in front.strip().splitlines())
        docs[path.stem] = {"id": path.stem, **meta, "text": body.strip()}
    return docs


DOCS = _load_docs()
MAP = json.loads((HERE / "map.json").read_text())
NODES = {n["name"].lower(): n for n in MAP["nodes"]}


# ------------------------------------------------------------------ raw tools

WORD = re.compile(r"[a-z0-9$]+")


def search_docs(query: str, limit: int = 8) -> list[dict]:
    """Keyword search across every document Acme has. Returns titles and a snippet."""
    terms = [t for t in WORD.findall(query.lower()) if len(t) > 2]
    scored = []
    for d in DOCS.values():
        words = WORD.findall(f"{d['title']} {d['text']}".lower())
        if not words:
            continue
        hits = sum(words.count(t) for t in terms)
        matched = sum(1 for t in terms if t in words)
        if hits:
            # Favor documents that match more of the query, then more often.
            scored.append((matched, hits / math.sqrt(len(words)), d))
    scored.sort(key=lambda s: (s[0], s[1]), reverse=True)
    return [
        {"id": d["id"], "title": d["title"], "owner": d["owner"], "snippet": d["text"][:160]}
        for _, _, d in scored[:limit]
    ]


def read_doc(id: str) -> dict:
    """Read a whole document by id."""
    d = DOCS[id]
    return {"id": d["id"], "title": d["title"], "owner": d["owner"], "location": d["location"], "text": d["text"]}


# ------------------------------------------------------------------ semantic search

def _chunks() -> list[dict]:
    out = []
    for d in DOCS.values():
        for i, para in enumerate(p for p in re.split(r"\n\s*\n", d["text"]) if len(p) > 40):
            out.append({"doc": d["id"], "title": d["title"], "chunk": i, "text": para.strip()})
    return out


CHUNKS = _chunks()


def semantic_search(query_vector: list[float], k: int = 5) -> list[dict]:
    """Rank paragraphs by cosine similarity to the query embedding."""
    vectors = json.loads((HERE / "embeddings.json").read_text())["chunks"]
    scored = []
    for c in CHUNKS:
        v = vectors[f"{c['doc']}#{c['chunk']}"]
        scored.append((sum(a * b for a, b in zip(query_vector, v)), c))
    scored.sort(key=lambda s: s[0], reverse=True)
    return [{**c, "score": round(s, 3)} for s, c in scored[:k]]


# ------------------------------------------------------------------ map tools

def find_node(query: str) -> list[NodeRef]:
    """Find map nodes whose name contains the query."""
    q = query.lower()
    return [
        {"name": n["name"], "kind": n["kind"], "owner": n["owner"]}
        for n in MAP["nodes"]
        if q in n["name"].lower()
    ]


def get_node(name: str) -> Node:
    """A node with the links out of it. Each link says who wrote it."""
    n = NODES[name.lower()]
    links = [
        {"kind": l["kind"], "to": l["to"], "written_by": l["owner"]}
        for l in MAP["links"]
        if l["from"].lower() == name.lower()
    ]
    return {
        "name": n["name"],
        "kind": n["kind"],
        "owner": n["owner"],
        "summary": n["summary"],
        "has_source": "doc" in n,
        "links": links,
    }


def read_source(name: str) -> Source:
    """The source a node points at. A clause node returns only its section."""
    n = NODES[name.lower()]
    d = DOCS[n["doc"]]
    text = d["text"]
    if "section" in n:
        start = text.index(n["section"])
        rest = text[start + len(n["section"]):]
        end = re.search(r"\n#{2,3} ", rest)
        text = (n["section"] + rest[: end.start() if end else None]).strip()
    return {"name": n["name"], "owner": n["owner"], "location": d["location"], "text": text}
