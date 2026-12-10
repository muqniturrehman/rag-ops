import os, time
import httpx
from pydantic import BaseModel
from prometheus_client import Counter, Histogram
from qdrant_client import QdrantClient
from tenacity import retry, stop_after_attempt, wait_exponential
from common.service import create_app
from common.logging_setup import get_logger, request_id_var

app = create_app("retrieval")
log = get_logger("retrieval")
qd = QdrantClient(url=os.environ["QDRANT_URL"], timeout=10, check_compatibility=False)
B = [0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 5]
EMB_LAT = Histogram("query_embedding_latency_seconds", "Query embedding time", buckets=B)
RET_LAT = Histogram("retrieval_latency_seconds", "Qdrant search time", buckets=B)
TOP_SCORE = Histogram("retrieval_top_score", "Best score per query",
                      buckets=[0.3, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 0.9, 1])
ABSTAIN = Counter("retrieval_abstain_total", "Queries below the score threshold")

class RetrieveRequest(BaseModel):
    query: str
    top_k: int = int(os.environ.get("TOP_K", 5))
    collection: str | None = None
    score_threshold: float | None = None

@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=0.2, max=2), reraise=True)
def embed_query(text: str) -> list[float]:
    r = httpx.post("http://embedding:8000/embed", json={"texts": [text], "is_query": True},
                   headers={"X-Request-ID": request_id_var.get()}, timeout=5)
    r.raise_for_status()
    return r.json()["vectors"][0]

@app.post("/retrieve")
def retrieve(req: RetrieveRequest):
    t0 = time.perf_counter()
    vector = embed_query(req.query)
    t1 = time.perf_counter()
    EMB_LAT.observe(t1 - t0)
    points = qd.query_points(req.collection or os.environ["QDRANT_COLLECTION"], query=vector,
                             limit=req.top_k, with_payload=True).points
    RET_LAT.observe(time.perf_counter() - t1)
    chunks = [{**p.payload, "score": round(p.score, 4)} for p in points]
    top = chunks[0]["score"] if chunks else 0.0
    threshold = req.score_threshold if req.score_threshold is not None else float(os.environ["SCORE_THRESHOLD"])
    abstain = top < threshold
    TOP_SCORE.observe(top)
    if abstain:
        ABSTAIN.inc()
    log.info("retrieved", extra={"top_score": top, "abstain": abstain,
             "doc_ids": sorted({c["file_name"] for c in chunks}), "n_chunks": len(chunks)})
    return {"chunks": chunks, "abstain": abstain, "top_score": top}