import hashlib, json, os
from pathlib import Path
import redis
from fastapi import HTTPException, UploadFile
from prometheus_client import Counter
from common.service import create_app
from common.logging_setup import get_logger

app = create_app("ingestion-api")
log = get_logger("ingestion-api")
r = redis.Redis.from_url(os.environ["REDIS_URL"])
RAW, INBOX = Path("/data/raw"), Path("/data/inbox")
INBOX.mkdir(parents=True, exist_ok=True)
QUEUED = Counter("ingest_queued_total", "Files queued or skipped", ["status"])

def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()

def enqueue(p: Path, collection: str, size: int, overlap: int) -> dict:
    h = sha256(p)
    done_key = f"ingested:{collection}"
    if r.sismember(done_key, h) or not r.set(f"lock:{collection}:{h}", 1, nx=True, ex=3600):
        log.info("duplicate skipped", extra={"file_name": p.name, "doc_id": h})
        QUEUED.labels("duplicate").inc()
        return {"file": p.name, "status": "duplicate", "file_hash": h}
    r.rpush("ingest_queue", json.dumps({"path": str(p), "doc_id": h, "file_name": p.name,
            "collection": collection, "size": size, "overlap": overlap}))
    QUEUED.labels("queued").inc()
    return {"file": p.name, "status": "queued", "file_hash": h}

def defaults(collection, size, overlap):
    return (collection or os.environ["QDRANT_COLLECTION"],
            size or int(os.environ["CHUNK_SIZE"]),
            overlap if overlap is not None else int(os.environ["CHUNK_OVERLAP"]))

@app.post("/ingest")
async def ingest(file: UploadFile, collection: str | None = None,
                 size: int | None = None, overlap: int | None = None):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "only PDF files are accepted")
    dest = INBOX / file.filename
    dest.write_bytes(await file.read())
    return enqueue(dest, *defaults(collection, size, overlap))

@app.post("/ingest/scan")
def scan(collection: str | None = None, size: int | None = None, overlap: int | None = None):
    args = defaults(collection, size, overlap)
    return [enqueue(p, *args) for p in sorted(RAW.glob("*.pdf"))]