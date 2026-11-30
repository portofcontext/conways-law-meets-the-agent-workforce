# /// script
# requires-python = ">=3.11"
# dependencies = ["fastembed==0.7.3"]
# ///
"""Maintainers only: embed Acme's paragraphs and the workshop question.
Attendees never run this; embeddings.json ships in the repo."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
from acme.tools import CHUNKS
from workshop_question import QUESTION
from fastembed import TextEmbedding

MODEL = "BAAI/bge-small-en-v1.5"
model = TextEmbedding(MODEL)
texts = [f"{c['title']}\n{c['text']}" for c in CHUNKS]
vecs = list(model.embed(texts))
q = list(model.query_embed([QUESTION]))[0]
out = {"model": MODEL, "query": QUESTION, "query_vector": [round(float(x), 5) for x in q],
       "chunks": {f"{c['doc']}#{c['chunk']}": [round(float(x), 5) for x in v] for c, v in zip(CHUNKS, vecs)}}
Path(__file__).parent.joinpath("acme/embeddings.json").write_text(json.dumps(out))
print(len(vecs), "chunks embedded with", MODEL)
