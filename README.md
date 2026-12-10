# RAGOps: Scalable RAG System for Insurance Policy Q&A

MLOps Assignment 03 · Group: **Muqnit**, **Farhan**

A Retrieval-Augmented Generation system that answers questions about UBL Insurers policy wordings (motor, home, domestic travel, international travel, personal accident) with source citations. It abstains when the documents don't contain the answer. Offline ingestion and online querying are separate, independently scalable pipelines that share a 3-node Qdrant cluster. The whole system is monitored with Prometheus, Grafana and Loki.

📄 **Full technical report:** [`docs/report.md`](docs/report.md) (PDF: `docs/RAGOps_Report.pdf`)

![Architecture](docs/architecture.png)

---

## Architecture at a glance

```
OFFLINE  data/raw/*.pdf ─► ingestion-api ─► Redis queue ─► ingestion-worker ×2 ─► embedding ×2 ─► Qdrant ×3
ONLINE   user ─► nginx :8080 ─► gateway ×2 ─► retrieval ×2 ─► embedding ×2 + Qdrant ×3
                                    └──────► generation ×2 ─► Groq LLM API
MONITOR  Prometheus ◄─ every service /metrics · Promtail ─► Loki · Grafana · cAdvisor
```

| Component | Technology |
|---|---|
| Vector database | Qdrant 1.20, 3 nodes, 3 shards, replication factor 2 |
| Embedding model | `BAAI/bge-small-en-v1.5` (384-dim) via fastembed / ONNX, CPU |
| LLM | `openai/gpt-oss-20b` on Groq (OpenAI-compatible API) |
| API | FastAPI + uvicorn, behind nginx |
| Queue / dedupe | Redis |
| Orchestration | Docker Compose |
| Monitoring / logs | Prometheus, Grafana, Loki + Promtail, cAdvisor |
| Load testing | Locust |
| Evaluation | Ragas 0.2.15 + retrieval metrics (page hit rate, MRR) |

---

## Prerequisites

- Docker Desktop (WSL2 backend on Windows), with at least 8 GB RAM for Docker
- A free Groq API key from https://console.groq.com
- Python 3.11+ on the host, only for the evaluation and load-test scripts

## Deployment

```bash
git clone https://github.com/muqniturrehman/rag-ops.git
cd rag-ops
cp .env.example .env            # Windows: copy .env.example .env
# edit .env and set GROQ_API_KEY

docker compose up --build -d    # first build downloads ~250 MB
docker compose ps               # wait until services show (healthy)

# create the vector collection (3 shards, replication 2)
docker compose run --rm ingestion-api python scripts/init_qdrant.py

# index every PDF in data/raw
curl -X POST http://localhost:8001/ingest/scan
docker compose logs -f ingestion-worker     # wait for "document indexed"
```

Scale any stateless service independently:

```bash
docker compose up -d --no-recreate --scale gateway=4 --scale retrieval=4 --scale embedding=4 --scale generation=4
```

### Configuration (`.env`)

| Variable | Default | Meaning |
|---|---|---|
| `GROQ_API_KEY` | — | Groq API key (never committed) |
| `LLM_BASE_URL` | `https://api.groq.com/openai/v1` | Set to `http://mock-llm:8000/v1` for load tests |
| `LLM_MODEL` | `openai/gpt-oss-20b` | Groq chat model |
| `EMBEDDING_MODEL` / `EMBEDDING_DIM` | `BAAI/bge-small-en-v1.5` / `384` | Embedding model |
| `QDRANT_COLLECTION` | `insurance_c512_o10` | Collection queried by default |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `512` / `51` | Tokens per chunk / overlap |
| `TOP_K` | `8` | Chunks retrieved per question |
| `SCORE_THRESHOLD` | `0.58` | Below this top score the system abstains |

---

## API

| Method & URL | Purpose |
|---|---|
| `POST http://localhost:8080/query` | Ask a question |
| `POST http://localhost:8001/ingest` | Upload one PDF (multipart `file`) |
| `POST http://localhost:8001/ingest/scan` | Index all PDFs in `data/raw/` (skips duplicates) |
| `GET  /health`, `GET /metrics` | On every service |

**Query request**

```json
{"question": "Does home insurance cover theft? What conditions apply?", "top_k": 8}
```

Optional fields: `collection` (query another collection) and `retrieve_only` (return retrieved chunks without calling the LLM; used for evaluation).

**Query response** (shortened)

```json
{
  "request_id": "97f46ef489827b07b5dc1d2f8f183813",
  "answer": "Home insurance covers theft only after actual forcible and violent entry ... [4]",
  "citations": [{"ref": 4, "file_name": "home_householder.pdf", "page": 12,
                 "section": "Burglary And House Breaking Endorsement"}],
  "abstained": false,
  "retrieved": [{"file_name": "home_householder.pdf", "page": 12, "score": 0.7313}],
  "latency_ms": {"embed_retrieve": 64.5, "generate": 1461.4, "total": 1525.9}
}
```

When the documents don't support an answer: `"abstained": true` and `"answer": "I don't have enough information in the policy documents to answer that."`

**Ingest response**

```json
[{"file": "motor_private_car.pdf", "status": "queued", "file_hash": "a45074b2..."},
 {"file": "travel_domestic.pdf", "status": "duplicate", "file_hash": "ae80d89e..."}]
```

Interactive API docs (Swagger): http://localhost:8001/docs (ingestion), and `/docs` on each internal service.

---

## Monitoring

| UI | URL |
|---|---|
| Grafana (dashboard "RAG System") | http://localhost:3000 |
| Prometheus (targets, alerts) | http://localhost:9090 |
| Qdrant dashboard | http://localhost:6333/dashboard |
| **Live Grafana URL** | https://popular-karen-removable-sells.trycloudflare.com (viewer: `instructor`) |

The live URL is a Cloudflare quick tunnel (`cloudflared tunnel --url http://localhost:3000`). It changes if the tunnel restarts.

**Alerts:** HighP95Latency, HighErrorRate, ServiceDown, GatewayUnavailable, IngestionFailures (`infra/prometheus/alerts.yml`).

**Logs:** JSON lines with `timestamp`, `service`, `request_id`. Trace one request in Grafana → Explore → Loki: `{service=~".+"} |= "<request_id>"`.

---

## Dataset

Five UBL Insurers policy wordings in `data/raw/` (62 pages → 110 chunks at 512 tokens). File hashes: [`data/MANIFEST.md`](data/MANIFEST.md).

| File | Policy | Pages |
|---|---|---|
| `motor_private_car.pdf` | Motor (private car) | 3 |
| `home_householder.pdf` | Home (householder) | 14 |
| `travel_domestic.pdf` | Domestic air travel | 19 |
| `travel_international.pdf` | International travel | 23 |
| `other_personal_accident.pdf` | 24/7 Muhafiz personal accident | 3 |

## Evaluation questions

50 questions with reference answers and source file/page: [`eval/dataset.jsonl`](eval/dataset.jsonl) (from `eval/muqnit.jsonl` and `eval/farhan.jsonl`).

| Category | Count |
|---|---|
| Simple factual | 15 |
| Complex and conditional | 10 |
| Cross-document | 10 |
| Exclusions and limitations | 5 |
| Unanswerable | 5 |
| Irrelevant | 5 |

Format, one JSON object per line:

```json
{"id": "M06", "category": "complex_conditional", "question": "Is a burglary loss covered under the home policy if the house had been empty for 45 days?", "reference_answer": "No, unless the company gave prior written consent ...", "reference_sources": [{"file": "home_householder.pdf", "page": 12}], "answerable": true}
```

---

## Running the evaluation

```bash
pip install httpx pandas "ragas==0.2.15" "langchain<0.4" "langchain-core<0.4" "langchain-community<0.4" "langchain-openai<0.4" "langchain-huggingface<0.4" "openai<2" sentence-transformers

python eval/merge.py                                                # build eval/dataset.jsonl

# Retrieval experiments (no LLM tokens): chunk size, overlap, top-k
python eval/retrieval_eval.py k5_c512_o10 insurance_c512_o10 5      # -> eval/results/retrieval_summary.csv

# End-to-end answers + Ragas
python eval/collect.py baseline_c512_o10_k6 insurance_c512_o10 6
JUDGE_API_KEY=... JUDGE_MODEL=openai/gpt-oss-120b python eval/ragas_eval.py baseline_c512_o10_k6
                                                                    # -> eval/results/summary.csv
```

Experiment collections are built with `init_qdrant.py <name>`, then `POST /ingest/scan?collection=<name>&size=<tokens>&overlap=<tokens>`.

| Experiment | Setting | Page hit rate | MRR |
|---|---|---|---|
| Top-k (512, 10%) | 3 / 5 / 8 / 10 | 0.84 / 0.96 / 0.96 / **1.00** | 0.733 / 0.761 / 0.761 / 0.766 |
| Chunk size (10%, k5) | 128 / 256 / 512 | **1.00** / 0.96 / 0.96 | 0.757 / 0.720 / 0.761 |
| Overlap (512, k5) | 0% / 10% / 20% | 0.96 / 0.96 / 0.96 | 0.775 / 0.761 / **0.781** |

Details and trade-offs are in the report, section 7.

## Load testing

```bash
pip install locust
# set LLM_BASE_URL=http://mock-llm:8000/v1 in .env, then: docker compose up -d --force-recreate generation
./loadtest/run_matrix.ps1        # 1/2/4 replicas × 1/10/25/50/100 users -> loadtest/results/
python loadtest/plot.py          # graphs -> docs/graphs/
```

Mock-LLM results measure the infrastructure; real-LLM results are reported separately, because Groq's free tier limits throughput (see [`docs/llm-limits.md`](docs/llm-limits.md)).

## Reliability tests

See [`docs/failure-tests.md`](docs/failure-tests.md) and the report, section 9: embedding replica failure, Qdrant node failure, LLM unavailable, invalid document, duplicate document, high load, context unavailable.

---

## Repository layout

```
common/                  shared FastAPI app factory, JSON logging with request IDs
services/
  embedding/             POST /embed
  retrieval/             POST /retrieve (+ abstention threshold)
  generation/            POST /generate (Groq, retries, citations, token/cost metrics)
  gateway/               POST /query (entry point)
  ingestion/             api.py, worker.py, parser.py, chunker.py
  mock_llm/              OpenAI-compatible fake LLM for load tests
scripts/                 init_qdrant.py, ask.py (10 sample questions)
infra/                   nginx, prometheus (+ alerts), promtail, grafana provisioning + dashboard
eval/                    questions, collect.py, ragas_eval.py, retrieval_eval.py, results/
loadtest/                locustfile.py, run_matrix.ps1, plot.py, results/
data/raw/                policy PDFs + MANIFEST.md
docs/                    report, architecture diagram, evidence, graphs
Dockerfile · docker-compose.yml · requirements.txt · .env.example
```

## Security

- `GROQ_API_KEY` is only in `.env`, which is git-ignored; `.env.example` holds placeholders.
- Logs never contain API keys, full prompts or full chunk texts.
- The public Grafana link uses a read-only viewer account.
