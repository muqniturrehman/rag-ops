import os, time
from pydantic import BaseModel
from prometheus_client import Counter, Histogram
from fastembed import TextEmbedding
from common.service import create_app

app = create_app("embedding")
model = TextEmbedding(os.environ["EMBEDDING_MODEL"], cache_dir="/models")

LATENCY = Histogram("embedding_latency_seconds", "Time to embed one request", ["kind"])
TEXTS = Counter("embedding_texts_total", "Texts embedded", ["kind"])

class EmbedRequest(BaseModel):
    texts: list[str]
    is_query: bool = False

@app.post("/embed")
def embed(req: EmbedRequest):
    kind = "query" if req.is_query else "document"
    start = time.perf_counter()
    if req.is_query:
        vecs = [v.tolist() for v in model.query_embed(req.texts)]   # adds bge's query instruction
    else:
        vecs = [v.tolist() for v in model.embed(req.texts, batch_size=16)]
    LATENCY.labels(kind).observe(time.perf_counter() - start)
    TEXTS.labels(kind).inc(len(req.texts))
    return {"vectors": vecs, "dim": len(vecs[0]) if vecs else 0}