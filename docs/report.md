# RAGOps Assignment 03: Scalable RAG System for Insurance Policy Q&A

**Course:** Machine Learning Operations (MLOps)
**Group:** Muqnit, Farhan
**Repository:** https://github.com/muqniturrehman/rag-ops
**Date:** 10 December 2026
**Updated:** 22 December 2026 (sections 5.2 to 5.4, 8 and 9, the limitations and the evidence listed in Appendix A were completed after the original date)

> Items marked **Not completed** or **not run** were not done. They are reported as such and no figures have been estimated for them. Results that were produced after 10 December 2026 are dated in the text.

---

## 1. Summary

We built a containerised Retrieval-Augmented Generation (RAG) system that answers questions about UBL Insurers policy wordings (motor, home, domestic travel, international travel and personal accident). The system has two independently deployable pipelines that share a 3-node Qdrant cluster:

- an **offline ingestion pipeline** that parses PDFs, chunks them by tokens, embeds them and indexes them with duplicate protection;
- an **online query pipeline** that retrieves relevant chunks, generates an answer with source citations through the Groq LLM API, and abstains when evidence is missing.

Everything is deployed with one command (`docker compose up --build -d`), monitored with Prometheus and Grafana, logged centrally in Loki, and exposed through a public Grafana URL.

**Headline results**

| Measure | Result |
|---|---|
| Services running | 22 containers, all healthy |
| Prometheus targets up | 16 / 16 (services 10, Qdrant 3, workers 2, cAdvisor 1) |
| Alert rules loaded | 5 / 5 |
| Indexed corpus | 5 PDFs, 62 pages, 110 chunks (512 tokens, 10% overlap) |
| Qdrant layout | 3 nodes, 3 shards, replication factor 2, status green |
| Retrieval page hit rate (top-k 10) | 1.00 |
| Baseline generation run (25 questions) | 0 errors, 0 wrong abstentions |
| Off-topic abstention (Bitcoin) | blocked at retrieval (score 0.49 vs ≥ 0.67 for insurance questions) |
| Median end-to-end latency (real LLM) | 3.84 s |

---

## 2. Architecture

![Architecture](architecture.png)

### 2.1 Offline pipeline (ingestion)

```
data/raw/*.pdf ─► ingestion-api ─► Redis queue ─► ingestion-worker ×2 ─► embedding ×2 ─► Qdrant (3 nodes)
                  (SHA-256 dedupe)   (BLPOP)       (parse, chunk, embed, upsert)
```

1. **ingestion-api** (FastAPI) hashes each file with SHA-256. It skips the file if the hash is already recorded for that collection, or if a Redis `SET NX` lock shows another worker is processing it. Otherwise it pushes a job onto a Redis list.
2. **ingestion-worker** (2 replicas) takes jobs with `BLPOP`, parses the PDF with PyMuPDF (page numbers and section headings), splits it into token-based chunks, embeds them in batches of 32 and upserts them into Qdrant.
3. **Point IDs** are `uuid5(doc_id:chunk_index)`, so re-indexing overwrites instead of duplicating. A second check counts existing points for the `doc_id` before indexing.
4. **Failures** (corrupt or empty PDFs) are logged, pushed to an `ingest_failed` list and counted in Prometheus. The worker keeps running.
5. **Incremental indexing:** new files are indexed without touching existing ones, and the online pipeline stays available throughout.

### 2.2 Online pipeline (query)

```
User ─► nginx :8080 ─► gateway ×2 ─► retrieval ×2 ─► embedding ×2
                          │                 └──────► Qdrant (3 nodes)
                          └────────► generation ×2 ─► Groq API (openai/gpt-oss-20b)
```

1. **nginx** load-balances across gateway replicas. It re-resolves Docker DNS every 5 seconds, so newly scaled replicas get traffic.
2. **gateway** assigns a request ID, which is forwarded as `X-Request-ID` through every service. It calls retrieval, then generation, and records per-stage latency.
3. **retrieval** embeds the query, searches Qdrant and marks `abstain = true` if the best similarity score is below the threshold (0.58).
4. **generation** builds a prompt from numbered passages, calls Groq and extracts the `[n]` citations into file, page and section references.
5. **mock-llm** imitates the OpenAI response format with a 0.4–1.2 s delay. It is used for infrastructure load tests without spending LLM quota.

### 2.3 Services and scaling

| Service | Replicas | Scaling strategy | Exposed |
|---|---|---|---|
| nginx | 1 | load balancer | :8080 |
| gateway | 2 (tested 4) | stateless replicas | – |
| retrieval | 2 (tested 4) | stateless replicas | – |
| embedding | 2 (tested 4) | stateless replicas | – |
| generation | 2 (tested 4) | stateless replicas | – |
| ingestion-api | 1 | – | :8001 |
| ingestion-worker | 2 | multiple queue consumers | – |
| Qdrant | 3 nodes | 3 shards × replication 2 | :6333 (node 1) |
| Redis | 1 | job queue and dedupe state | – |
| Prometheus, Grafana, Loki, Promtail, cAdvisor | 1 each | independent monitoring stack | :9090, :3000, :3100 |

Scaled services have no fixed container names or host ports, so `docker compose up --scale <service>=4` works without clashes.

**All services running:**

![All services running](evidence/01_all_services.png)

---

## 3. Technology choices and design decisions

| Component | Choice | Reason |
|---|---|---|
| Vector DB | Qdrant 1.20 (3-node cluster) | Native sharding and replication, which the assignment requires |
| Embedding | `BAAI/bge-small-en-v1.5` via **fastembed** (ONNX, 384-dim) | CPU-only and small (~130 MB model, no PyTorch). Chosen after a PyTorch-based image (~1.3 GB) repeatedly failed to build over a slow, unstable connection. |
| LLM | `openai/gpt-oss-20b` on Groq, `reasoning_effort="low"` | Free tier, OpenAI-compatible API. The original model (`llama-3.1-8b-instant`) had been retired by Groq. |
| API | FastAPI + uvicorn | Async, typed, built-in OpenAPI docs |
| Chunking | Token-based `RecursiveCharacterTextSplitter` using the embedding model's tokenizer | Chunk size is measured in model tokens, as the assignment asks |
| Queue | Redis list + `SET NX` lock | Simple at-least-once processing with duplicate protection |
| Load testing | Locust | Python, headless CSV output |
| Evaluation | Ragas 0.2.15 + custom retrieval metrics | Ragas for answer quality; page-hit and MRR for retrieval experiments without LLM cost |

**Reliability features**

- Health checks on every Python service (`/health`); dependent services wait for `service_healthy`.
- Timeouts on every inter-service call (embedding 5 s, retrieval 15 s, generation 90 s, nginx 120 s).
- Bounded retries with exponential backoff: query embedding 3 attempts; LLM 5 attempts (2 s → 30 s) on connection, timeout, rate-limit and 5xx errors. After that, a clean HTTP 503 instead of a crash.
- Resource limits (CPU and memory) on scaled services, so replica comparisons are fair.
- Secrets: `GROQ_API_KEY` lives only in `.env`, which is git-ignored. `.env.example` is committed with placeholders.

**Abstention design (two layers)**

1. **Retrieval threshold.** If the top similarity score is below 0.58, the gateway returns the abstention message without calling the LLM. Insurance questions scored 0.67–0.77; "What is the price of Bitcoin today?" scored 0.49.
2. **Grounding rule.** The prompt requires every fact to cite a passage number, and the gateway treats an answer with no citation as unsupported and returns the abstention message. This caught "Does travel insurance cover damage to a spacecraft?", which scored 0.73 at retrieval because it looks like a travel-insurance question.

---

## 4. Dataset

| File | Policy type | Pages | Chunks (512 / 10%) |
|---|---|---|---|
| motor_private_car.pdf | motor | 3 | 14 |
| home_householder.pdf | home | 14 | 27 |
| travel_domestic.pdf | travel | 19 | 24 |
| travel_international.pdf | travel | 23 | 39 |
| other_personal_accident.pdf | other | 3 | 6 |
| **Total** | | **62** | **110** |

- Source: UBL Insurers policy wordings (https://ublinsurers.com/media/policy-wordings). File hashes are listed in `data/MANIFEST.md`.
- Several wordings on the website were published as images only. Text versions were obtained for motor and home; the OCR path (Tesseract fallback in the parser) was designed but not needed for the final set.
- Each chunk stores `doc_id` (SHA-256), `file_name`, `policy_type`, `page`, `section`, `chunk_index` and `text`. Keyword payload indexes exist on `doc_id`, `policy_type` and `file_name`.

**Qdrant cluster: 3 peers, Raft leader elected:**

![Qdrant cluster](evidence/02_qdrant_cluster.png)

**Collection: 110 points, 3 shards, replication factor 2, payload indexes:**

![Qdrant collection](evidence/03_qdrant_collection.png)

**Stored chunk payload:**

![Qdrant point payload](evidence/04_qdrant_point_payload.png)

**Evaluation questions:** 50 in total (`eval/dataset.jsonl`).

| Category | Count | Author |
|---|---|---|
| Simple factual | 15 | Farhan 10, Muqnit 5 |
| Complex and conditional | 10 | Muqnit |
| Cross-document | 10 | Muqnit |
| Exclusions and limitations | 5 | Farhan |
| Unanswerable | 5 | Farhan |
| Irrelevant | 5 | Farhan |

Every question has a reference answer and source file plus page. Some questions were drafted with AI assistance from the policy text, and each reference answer was manually checked against the cited page.

---

## 5. Monitoring and logging

### 5.1 Metrics

All Python services expose `/metrics` (prometheus-fastapi-instrumentator plus custom metrics). Prometheus finds every replica through Docker DNS service discovery and scrapes every 5 s.

| Required metric | Prometheus metric / query |
|---|---|
| Request throughput | `sum(rate(rag_queries_total[1m]))` |
| End-to-end latency, P50/P95/P99 | `histogram_quantile(q, sum by (le)(rate(rag_query_duration_seconds_bucket[1m])))` |
| Embedding / retrieval / LLM latency | `query_embedding_latency_seconds`, `retrieval_latency_seconds`, `llm_latency_seconds` |
| Error rate | `rag_queries_total{outcome="error"}` ÷ total |
| Abstention rate | `rag_queries_total{outcome="abstained"}` ÷ total |
| CPU and memory per service | cAdvisor `container_cpu_usage_seconds_total`, `container_memory_working_set_bytes` |
| Token consumption | `llm_tokens_total{type="input"|"output"}` |
| LLM cost | `llm_cost_usd_total` |
| Ingestion throughput | `ingest_chunks_total`, `ingest_documents_total{status}` |
| Qdrant statistics | Qdrant `/metrics` (vectors, request latency) + cAdvisor storage |

**Target health:** 16 / 16 up (cAdvisor 1/1, ingestion-worker 2/2, Qdrant 3/3, services 10/10). Evidence: `docs/evidence/08_prometheus_targets.png`.

![Prometheus targets](evidence/08_prometheus_targets.png)

### 5.2 Alerts

| Alert | Condition | Severity |
|---|---|---|
| HighP95Latency | P95 `/query` latency > 5 s for 1 min | warning |
| HighErrorRate | error rate > 5% for 1 min | critical |
| ServiceDown | any target `up == 0` for 30 s | critical |
| GatewayUnavailable | no healthy gateway replica for 30 s | critical |
| IngestionFailures | any failed document in 5 min | warning |

All 5 rules are loaded and evaluating (`docs/evidence/09_alert_rules.png`). **ServiceDown test (20 December 2026):** `qdrant-2` was stopped; after about one minute Prometheus reported `ServiceDown` as `firing` for `qdrant-2:6333` (`docs/evidence/alert_firing.png`). After the node was started again there were 0 active alerts, the cluster had 3 peers again and the collection still held 110 points (`docs/evidence/alert_cleared.png`). Separately, `GatewayUnavailable` was seen `firing` while no gateway was running and went back to `inactive` after one started (checked through the Prometheus rules API; no screenshot).

![Alert rules](evidence/09_alert_rules.png)

![ServiceDown firing](evidence/alert_firing.png)

![ServiceDown cleared](evidence/alert_cleared.png)

### 5.3 Centralised logging

Every service writes one JSON log line per event with `timestamp`, `level`, `service`, `request_id` and event fields (path, status, duration, top score, number of citations, error type). Promtail ships container logs to Loki, labelled by compose service. No API keys, full prompts or full chunk texts are logged.

Example (`docs/evidence/10_structured_logs.png`):

```json
{"timestamp": "2026-12-10 14:18:38,501", "level": "INFO", "service": "gateway",
 "request_id": "0ab59664e2c5d292d4ecc19077aa1c70", "message": "query answered",
 "outcome": "answered", "top_score": 0.7237, "n_citations": 2, "total_ms": 2945.2}
```

![Structured logs](evidence/10_structured_logs.png)

One request can be traced across gateway → retrieval → embedding → generation in Grafana Explore with `{service=~".+"} |= "<request_id>"`. **Trace of one request:** the question "Does motor insurance cover damage caused by flooding?" (request `d8d9a6c0bdac3ab738eef9cfa85725ce`, `scripts/ask.py` run of 16 December 2026) was searched in Loki with `{service=~".+"} |= "d8d9a6c0bdac3ab738eef9cfa85725ce"`. The query returned 6 log lines: gateway 2, retrieval 2, generation 1 and embedding 1. The logs give 793 ms for the retrieval call, 802 ms for the generation call and 1,676 ms for the whole request at the gateway.

![Loki trace of one request](evidence/loki_trace.png)

### 5.4 Grafana and live URL

- Dashboard "RAG System" (exported as `infra/grafana/dashboards/rag.json`): 7 panels, namely throughput, latency P50/P95/P99, error rate, abstention rate, stage latency P95 (embedding, retrieval, LLM), LLM tokens and LLM cost. Prometheus and Loki are provisioned as Grafana data sources (`infra/grafana/provisioning/datasources/ds.yml`). **Not built:** the CPU and memory per service panels (cAdvisor exposed only raw cgroup paths, with no container or service labels, on the test laptop's Docker Desktop, so per-container figures come from `docker stats` snapshots in `loadtest/results/stats_*.csv`), and the ingestion throughput and Qdrant statistics panels. In dashboards fed by the mock LLM, the token panel shows the mock's fixed token counts, the abstention panel stays at 0% because the mock always answers with a citation, and the cost panel shows $0 because the price settings are 0.0 (free tier).

![RAG System dashboard](evidence/dashboard_full.png)
- **Live URL:** https://popular-karen-removable-sells.trycloudflare.com (Cloudflare quick tunnel; viewer account `instructor`). Verified from a phone on mobile data (`docs/evidence/live_grafana_url.jpg`). The Loki datasource shows 6.04 MB of logs ingested.

<img src="evidence/live_grafana_url.jpg" alt="Live Grafana URL on a phone" width="280"> <img src="evidence/live_grafana_url_2.jpg" alt="Grafana alerts and Loki on a phone" width="280">

---

## 6. Functional results

### 6.1 Sample questions from the assignment (final configuration, top-k 8)

| # | Question | Result |
|---|---|---|
| 1 | What risks are covered under the motor insurance policy? | ✅ answered, cites motor p.1 (lists accident, fire, theft, flood, …) |
| 2 | What are the major exclusions under the home insurance policy? | ❌ abstained (exclusions are spread over many endorsement pages) |
| 3 | Does international travel insurance cover medical emergencies? | ✅ answered, cites international pp. 5, 7, 22 |
| 4 | What documents are required to submit a motor insurance claim? | ❌ abstained (motor policy has notice conditions, not a document list) |
| 5 | Does motor insurance cover damage caused by flooding? | ⚠️ rate-limited in that run; Q1's answer shows flood is covered |
| 6 | Difference between domestic and international travel cover? | ✅ answered, cites both travel PDFs |
| 7 | Under what circumstances can a claim be rejected? | ✅ answered, cites 3 policies |
| 8 | Does home insurance cover theft? What conditions apply? | ✅ answered, cites home p.12 (forcible and violent entry) |
| 9 | Does travel insurance cover damage to a spacecraft? | ✅ correctly abstained (no citation, so grounding rule) |
| 10 | What is the price of Bitcoin today? | ✅ correctly abstained at retrieval (score 0.49) |

Evidence: `docs/evidence/12_sample_questions.txt`.

### 6.2 Prompt engineering finding

The first prompt ("if the passages do not contain the answer, reply exactly …") made the model abstain on 3 of 8 answerable questions. Allowing partial, cited answers and requiring at least one citation fixed most of these. Treating uncited answers as abstentions made spacecraft abstain correctly. Raising top-k from 5 to 8 cut wrong abstentions on the sample set from 4 to 2.

### 6.3 Baseline generation run (Muqnit's 25 answerable questions, 512 / 10% / top-k 6)

| Measure | Value |
|---|---|
| Errors | 0 / 25 |
| Wrong abstentions | 0 / 25 |
| Mean end-to-end latency | 4.99 s |
| Median latency | 3.84 s |
| P95 latency | 10.98 s |
| Min / max | 2.07 s / 11.17 s |
| Mean latency, simple factual | 3.85 s |
| Mean latency, complex/conditional | 3.59 s |
| Mean latency, cross-document | 6.97 s |

Cross-document questions take about twice as long, because the model reasons over passages from two policies and writes longer answers. All four answers above 10 s are cross-document comparisons.

![Baseline collection run](evidence/11_eval_collect.png)

### 6.4 Ragas evaluation (baseline)

Judge LLM: `openai/gpt-oss-120b` on Groq; embeddings for answer relevancy: `all-MiniLM-L6-v2`; 2 parallel workers.

| Metric | Score |
|---|---|
| Faithfulness | **0.718** |
| Answer relevancy | **0.848** |
| Context precision (with reference) | **0.704** |
| Context recall | **0.950** |
| Answer correctness | **0.601** |
| Avg / P95 latency | 4.99 s / 10.98 s |
| Correct abstention (unanswerable + irrelevant) | **Not completed** for the full set of 25 questions. On the two assignment sample cases the system abstained correctly: Bitcoin and spacecraft (section 6.1). |

Source: `eval/results/summary.csv`, `eval/results/baseline_c512_o10_k6_ragas.csv`.

**Interpretation**

- **Context recall 0.95:** retrieval almost always brings back the evidence needed for the reference answer. This agrees with the 0.96 page hit rate in section 7.
- **Answer relevancy 0.85:** answers address the question asked.
- **Context precision 0.70:** about 30% of retrieved chunks are not useful for the answer. That is the cost of retrieving 6 chunks to keep recall high; a reranker would improve it (section 12).
- **Faithfulness 0.72:** most claims are supported by the retrieved passages. Lower scores come mainly from cross-document answers that combine and paraphrase several clauses, and from the model adding general phrasing ("subject to policy terms") that the judge counts as unsupported.
- **Answer correctness 0.60:** the lowest score. Many answers are correct but longer or more general than the short reference answers, and partial answers to multi-part questions lose points. The grounding rule (cite or abstain) trades some completeness for safety.

**Run notes.** The judge (`openai/gpt-oss-120b`) made 125 metric evaluations (25 questions × 5 metrics) over 65 minutes. In the last part of the run the judge account reached Groq's daily limit (200,000 tokens per day) and a few evaluations failed with `RateLimitError` or timeouts. Ragas excludes failed evaluations, so the scores are averages over the successful ones. This was evaluated on the 25 answerable questions only; abstention on unanswerable and irrelevant questions is measured separately.

---

## 7. Experiments: chunk size, overlap and top-k

### 7.1 Method

Groq's free tier allows **200,000 tokens per day per model**. One RAG query uses about 3,450 tokens, so the limit is about 57 queries per day. A full Ragas evaluation for every configuration (7 configurations × 50 questions, plus judge calls) would need over 1 million tokens.

So the three parameters were compared on **retrieval metrics, which need no LLM calls**, and the full Ragas evaluation was run on the chosen baseline only. Chunk size, overlap and top-k change *what is retrieved*, so retrieval quality is the right measure for them.

- **Page hit rate:** share of answerable questions where a retrieved chunk comes from a cited reference page.
- **File hit rate:** the same, at document level.
- **MRR:** mean reciprocal rank of the first chunk from a reference page.
- **Latency:** retrieval round trip (laptop → nginx → gateway → retrieval → embedding + Qdrant).

Each configuration has its own Qdrant collection (`insurance_c{size}_o{overlap}`). Chunk sizes are 128 / 256 / 512 because bge-small accepts at most 512 tokens.

### 7.2 Results (25 answerable questions)

| Experiment | Setting | Chunks | Page hit | File hit | MRR | Avg latency | P95 latency |
|---|---|---|---|---|---|---|---|
| **Top-k** (512, 10%) | 3 | 110 | 0.84 | 1.00 | 0.733 | 1213 ms | 1719 ms |
| | 5 | 110 | 0.96 | 1.00 | 0.761 | 1165 ms | 1475 ms |
| | 8 | 110 | 0.96 | 1.00 | 0.761 | 1014 ms | 1267 ms |
| | 10 | 110 | **1.00** | 1.00 | 0.766 | 1057 ms | 1490 ms |
| **Chunk size** (10%, k5) | 128 | 301 | **1.00** | 1.00 | 0.757 | 1362 ms | 1838 ms |
| | 256 | 170 | 0.96 | 1.00 | 0.720 | 1282 ms | 1755 ms |
| | 512 | 110 | 0.96 | 1.00 | 0.761 | 1165 ms | 1475 ms |
| **Overlap** (512, k5) | 0% | 109 | 0.96 | 1.00 | 0.775 | 1180 ms | 1572 ms |
| | 10% | 110 | 0.96 | 1.00 | 0.761 | 1165 ms | 1475 ms |
| | 20% | 110 | 0.96 | 1.00 | **0.781** | 1150 ms | 1318 ms |

Raw output (`eval/results/retrieval_summary.csv`):

![Experiment results](evidence/13_experiments_table.jpg)

These retrieval metrics cover the 25 answerable questions only. A rerun on all 50 questions with `eval/retrieval_eval.py` to add correct-abstention figures was **not completed** before the deadline.

### 7.3 Trade-offs

**Top-k (largest effect).** With 3 chunks, the reference page was missing for 16% of questions; 5 chunks cut that to 4%, and 10 found every one. Retrieval latency hardly changes, because query embedding dominates it. The real cost is **LLM input**: each extra chunk adds about 400–500 tokens, so k = 10 costs about twice the tokens of k = 5. On a 200,000 tokens/day quota, that halves the number of queries per day. More context also made cross-document answers slower (7 s vs 3.6 s).

**Chunk size.** 128-token chunks hit the exact page every time, but they produce 2.7× more vectors (301 vs 110), take longer to index and search, and give the LLM fragments with less surrounding context, which risks incomplete answers for conditional questions. 256 was worst on MRR (0.720). 512 balances recall, storage and answer coherence.

**Overlap.** The effect is small: MRR 0.775 / 0.761 / 0.781 for 0 / 10 / 20%. With 25 questions, one question changes the hit rate by 0.04, so these differences are within noise. Overlap matters more when key sentences fall on chunk boundaries; these policies are clause-structured, so boundaries rarely split an answer.

**Chosen configuration:** 512 tokens, 10% overlap, top-k 6–8. It's the best balance of recall (0.96–1.00), answer context and LLM token cost.

### 7.4 Indexing cost

| Collection | Chunks | Time to index 5 PDFs (2 workers) |
|---|---|---|
| c128_o10 | 301 | ~60 s |
| c256_o10 | 170 | ~70 s |
| c512_o0 | 109 | ~60 s |
| c512_o20 | 110 | ~50 s |

The largest file (travel_international, 23 pages) takes 30–60 s per collection on CPU. Ingestion ran while the online pipeline kept serving queries.

---

## 8. Load testing and scalability

The load matrix used the mock LLM (0.4–1.2 s fixed delay), so it measures the infrastructure only and is reported separately from real end-to-end RAG performance. It was run with Locust (`loadtest/locustfile.py`, `loadtest/run_matrix.ps1`) at 1, 10, 25, 50 and 100 users, 2 minutes per level, on a 4-core, 8 GB laptop with Docker limited to about 4.8 GB. The load matrix was run only for the 1-replica and 2-replica configurations. The 4-replica load test and the 100-user level at 2 replicas were **not run**.

Hardware note: with one replica of each service the whole stack used about 2.5 GB, and each embedding replica uses about 1.1 to 1.6 GB, so a 4-replica load test of every service would not fit in that limit on the test laptop (estimate from the measured figures).

| Replicas | Users | Requests | Failures | Successful req/s | Avg latency | P95 latency |
|---|---|---|---|---|---|---|
| 1 | 1 | 51 | 0 | 0.43 | 899 ms | 1.27 s |
| 1 | 10 | 489 | 0 | 4.08 | 950 ms | 1.30 s |
| 1 | 25 | 1,099 | 0 | 9.13 | 1,208 ms | 1.90 s |
| 1 | 50 | 1,307 | 0 | 10.75 | 3,047 ms | 4.30 s |
| 1 | 100 | 1,316 | 1 (0.08%) | 10.39 | 7,573 ms | 9.30 s |
| 2 | 1 | 29 | 0 | 0.26 | 2,385 ms | 10.0 s |
| 2 | 10 | 145 | 10 (6.9%) | 1.07 | 6,852 ms | 15.0 s |
| 2 | 25 | 174 | 174 (100%) | 0.00 | 15,519 ms | 16.0 s |
| 2 | 50 | 306 | 306 (100%) | 0.00 | 17,783 ms | 23.0 s |
| 2 | 100 | not run | not run | not run | not run | not run |
| 4 | all | not run | not run | not run | not run | not run |

Source: `loadtest/results/summary.csv` and the `r*_u*_stats.csv` files. For 2 replicas at 25 and 50 users every request failed, so those latencies describe failed requests.

**Findings**

- **1 replica:** no failures up to 50 users. Throughput levelled off at about 10.4 to 10.8 requests per second from 50 users upward, while average latency kept growing (3.0 s at 50 users, 7.6 s at 100), which is what a saturated stack looks like. In a `docker stats` snapshot 60 s into the 50-user run (`stats_r1_u50.csv`), the embedding service used about 176% CPU (about 1.8 of the 4 cores) and retrieval about 54%, while every other service stayed under 20%. At 100 users the stage latency panel shows a P95 of about 4.5 s for embedding, about 1.3 s for the mock LLM and about 0.1 s for the Qdrant search. This is consistent with CPU embedding being the bottleneck, but it was not tested directly.
- **2 replicas (degraded runs, no scaling benefit):** the second configuration performed worse than the first at every level. At 25 and 50 users every request returned HTTP 503 after about 15 s, which is the gateway's timeout (254 `ReadTimeout` log lines in the surviving gateway replica; the second gateway's log was lost when it was scaled down). In the resource snapshots no service was near its CPU or memory limit (the two embedding replicas used 26 to 58% CPU each). **The cause was not established.** A first attempt at 2 replicas failed completely with connection refused because the infrastructure containers had restarted; its cause was not found either, and its files are kept in `loadtest/results/failed_r2_outage/`.
- **What this does not show:** it does not show that horizontal scaling does not help in general. It shows that on this single 4-core, 8 GB laptop, doubling every service did not improve the results, and its cause remains open.

![Throughput](graphs/success_rps.png)

![Average latency](graphs/avg_ms.png)

![P95 latency](graphs/p95_ms.png)

![Error rate](graphs/error_pct.png)

Peak of the 1-replica, 100-user run (14:16 to 14:18 UTC on 20 December 2026), mock LLM:

![Dashboard during the 1-replica 100-user run](evidence/load_peak_grafana1.png)

- The mock LLM (0.4–1.2 s fixed delay) isolates infrastructure performance; results are reported separately from the real LLM.
- **Real LLM (Groq `openai/gpt-oss-20b`), 1 user, 2 minutes:**

| Users | Requests | Failures | Throughput | Avg latency | Median | Max |
|---|---|---|---|---|---|---|
| 1 | 9 | 4 (44%) | 0.08 req/s | 10.7 s | 9.6 s | 17.2 s |

![Real-LLM Locust run](evidence/14_real_llm_load_test.png)

  Even one user cannot be served reliably on the free tier. All 4 failures were HTTP 503s returned after generation's bounded retries gave up on Groq `RateLimitError` responses. The system stayed up and returned clean errors, but real-LLM throughput is about 0.08 requests per second. Real-LLM concurrency is capped by Groq's free-tier limits (see `docs/llm-limits.md`): 200,000 tokens per day for `openai/gpt-oss-20b`, plus a per-minute token limit. In testing, three back-to-back queries already triggered `RateLimitError`.
- **Scaling check:** gateway, retrieval, embedding and generation scaled to 4 replicas each with `docker compose up --scale`; nginx and Prometheus picked up the new replicas automatically.

---

## 9. Reliability and fault-tolerance tests

| # | Scenario | Expected | Result | Evidence |
|---|---|---|---|---|
| 1 | Embedding replica fails | Requests go to the remaining replica | ✅ Two embedding replicas running; 120 requests (one per second) were sent directly to the retrieval service (no LLM call) and `embedding-2` was stopped 40 s into the loop. 120 of 120 requests succeeded, worst latency 3.10 s, and `embedding-2` had served 47 requests before it was stopped. Tested at low load and only on the retrieval-to-embedding path. | `fail_embedding.png`, `fail_embedding_loop.txt` |
| 2 | Qdrant node fails | Retrieval continues (replication 2) | ✅ With `qdrant-2` stopped, the same question sent through the gateway returned a cited answer in 1.37 s, and the collection stayed green with 110 points. The first query after a long idle period had returned HTTP 503 (gateway `ReadTimeout`; probably a cold start, not confirmed). After the restart the cluster had 3 peers and the alert cleared. | `alert_firing.png`, `fail_qdrant.png`, `alert_cleared.png` |
| 3 | LLM API unavailable | Bounded retries, clean error | ✅ Observed during Groq quota exhaustion: 5 retries with backoff, then HTTP 503 "temporarily unavailable"; no crash. Logged `RateLimitError` with Groq's message. The deliberate wrong-URL test was not run. Also observed on the test laptop: a retired model name made Groq return HTTP 404 `model_not_found` and generation returned a clean HTTP 503 after about 1.4 s, and a per-minute token limit (HTTP 429) was handled the same way. | `fail3_llm_down.txt` |
| 4 | Invalid document | Logged, worker keeps running | ✅ `fake.pdf` → "ingestion failed: Failed to open file"; workers stayed up | `06_invalid_file_test` |
| 5 | Duplicate document | No re-indexing | ✅ Re-scan returned all 5 files as `duplicate`; point count stayed 110 | `05_duplicate_test.json` |
| 6 | High concurrent load | Load balancing / backpressure | ✅ at 1 replica, degraded at 2 replicas: at 1 replica there were no failures up to 50 users and 1 HTTP 503 in 1,316 requests at 100 users, with throughput levelling off at about 10.4 req/s. At 2 replicas requests failed with 503 after about 15 s from 25 users upward, and the cause was not found. The 4-replica load test and the 100-user 2-replica run were not done (section 8). | `loadtest/results/`, `load_peak_grafana1.png` |
| 7 | Relevant context unavailable | Abstain | ✅ Bitcoin abstained at retrieval (0.49); spacecraft abstained via grounding rule | `12_sample_questions.txt` |

**Additional incidents handled during development**

- Qdrant consensus timeout when creating the collection on a freshly formed cluster: the collection was still created; the init script now waits 60 s and is idempotent.
- Groq model retirement (`NotFoundError`): switched to `openai/gpt-oss-20b` by changing one environment variable.
- Slow embedding start-up on a 4-core laptop: after recreating the stack, the embedding replica needed longer than the health-check window to load its model, so Compose reported "dependency failed to start" although the container became healthy a few minutes later. A first query sent shortly afterwards returned HTTP 503 (gateway `ReadTimeout` after 15 s, with the traceback in retrieval's embedding call). Direct calls to the embedding service took 0.1 to 0.15 s once it was running. The embedding service should be warmed up before any measurement. The same kind of 15-second gateway timeout was seen on the first queries after the stack had been idle on 10, 16 and 20 December. On the test laptop a newly created embedding replica needed about 9 to 12 minutes to become healthy: its model cache showed that the `nomic-embed-text-v1.5` model was downloaded at start-up, because the image itself contains only bge-small. Restarting a replica that already had the model took about one minute.
- Generation crash-loop caused by a broken edit: health checks marked the replicas unhealthy and the gateway returned 503s instead of hanging.

---

## 10. Bottlenecks

1. **LLM API quota.** 200,000 tokens/day and a per-minute token limit on Groq's free tier. This is the true throughput ceiling for real answers, regardless of how many replicas run.
2. **LLM latency.** Generation is 90–95% of end-to-end time (≈1.4 s of a 1.5 s simple answer; up to 11 s for cross-document comparisons).
3. **CPU embedding.** Query embedding dominates retrieval latency (~1 s round trip from the host, ~50–65 ms inside the cluster), and document embedding sets ingestion speed (up to 60 s for a 23-page PDF).
4. **Single Qdrant entry point.** Services connect through `qdrant-1`. Data survives a node failure through replication, but losing node 1 breaks client connections.

## 11. Limitations

- Small corpus (5 policies) and a 50-question evaluation set. A single question moves hit rates by 0.02–0.04.
- Ragas run on the baseline only, because of the LLM quota. Parameter comparisons use retrieval metrics.
- The LLM judge (gpt-oss-120b) can be inconsistent; Ragas scores are estimates.
- Section detection is heuristic (upper-case heading regex). Some PDFs produce "General" sections.
- Wrong abstentions remain on questions whose answers are spread over many pages (home exclusions) or absent from the wording (motor claim documents).
- Single-machine Docker Compose deployment; the public Grafana URL is a temporary quick tunnel.
- The development network was slow and unstable (15–20 kB/s, DNS drops), which forced the switch from PyTorch to the fastembed embedding stack.
- **Two configurations.** The dashboard, alert test, Loki trace, load tests and failure tests 1 and 2 (sections 5.2 to 5.4, 8 and 9) were produced on a second laptop. Its embedding service was configured with `nomic-ai/nomic-embed-text-v1.5` (768 dimensions) in `.env`, and its collection holds 768-dimensional vectors, while sections 2 to 4 and 6 to 7 describe the bge-small (384-dimension) configuration. Latency and score figures from the two laptops are therefore not directly comparable.
- The load tests used the mock LLM, covered only 1 and 2 replicas, and the 2-replica results are degraded for an unestablished reason (section 8).
- Per-container CPU and memory come from `docker stats` snapshots, not from a dashboard panel, because cAdvisor exposed no per-container labels on the test laptop.

## 12. Improvements

- **Caching:** Redis semantic cache for repeated questions, cutting LLM tokens and latency.
- **Reranking:** a cross-encoder over the top 20 chunks, to keep top-k 10 recall while sending only 5 chunks to the LLM.
- **Hybrid search:** BM25 + dense vectors for exact clause terms ("Rs. 500", "forcible entry").
- **Paid LLM tier or a local LLM** to remove the quota bottleneck.
- **GPU embedding** or a larger model for higher retrieval quality.
- **Qdrant client failover** across all three nodes.
- **Kubernetes** with horizontal pod autoscaling, and CI with automated Ragas regression checks.

---

## 13. How to run

```powershell
git clone https://github.com/muqniturrehman/rag-ops.git
cd rag-ops
copy .env.example .env          # add GROQ_API_KEY
docker compose up --build -d
docker compose run --rm ingestion-api python scripts/init_qdrant.py
curl.exe -X POST http://localhost:8001/ingest/scan
python scripts/ask.py           # 10 sample questions
```

| URL | Purpose |
|---|---|
| http://localhost:8080/query | Ask a question (`{"question": "...", "top_k": 8}`) |
| http://localhost:8001/ingest, /ingest/scan | Upload one PDF / index all of `data/raw` |
| http://localhost:3000 | Grafana |
| http://localhost:9090 | Prometheus |
| http://localhost:6333/dashboard | Qdrant |

Evaluation:

```powershell
python eval/retrieval_eval.py <config> <collection> <top_k>   # retrieval metrics, no LLM
python eval/collect.py <config> <collection> <top_k>           # answers from the live system
python eval/ragas_eval.py <config>                             # Ragas scoring
```

---

## Appendix A: Evidence files (`docs/evidence/`)

| File | Shows |
|---|---|
| 01_all_services.png | All containers running and healthy |
| 02_qdrant_cluster.png | 3 Raft peers, leader elected |
| 03_qdrant_collection.png | 110 points, 3 shards, replication 2, payload indexes |
| 04_qdrant_point_payload.png | Stored payload (doc_id, file_name, policy_type, page, section, chunk_index, text) |
| 05_duplicate_test.json | Re-scan returns `duplicate` |
| 06_invalid_file_test | Failed ingestion logged; worker running |
| 07_ingestion_log.txt | `document indexed` lines with chunk counts and durations |
| 08_prometheus_targets.png | 16/16 targets up |
| 09_alert_rules.png | 5 alert rules OK |
| 10_structured_logs.png | JSON logs with request IDs |
| 12_sample_questions.txt | 10 sample questions with answers and citations |
| 11_eval_collect.png | Baseline run: 25/25 answered, 0 errors |
| 13_experiments_table.jpg | Raw experiment results |
| 14_real_llm_load_test.png | Locust run against the real Groq LLM, 1 user |
| live_grafana_url.jpg, live_grafana_url_2.jpg | Public Grafana URL opened on a phone (mobile data) |
| experiments_retrieval.csv | Experiment results table |
| alert_firing.png, alert_cleared.png | ServiceDown firing for `qdrant-2` and cleared after restart (20 December) |
| loki_trace.png | One request traced across the services in Loki |
| dashboard_full.png | The 7-panel "RAG System" dashboard |
| load_peak_grafana1.png | Dashboard during the 1-replica, 100-user run (mock LLM) |
| fail_qdrant.png | Cited answer returned while `qdrant-2` was stopped |
| fail_embedding.png, fail_embedding_loop.txt | 120-request loop with one embedding replica stopped |
| `../loadtest/results/`, `graphs/` | Locust CSVs, resource snapshots, summary table and graphs |

## Appendix B: Use of AI tools

Claude was used to plan the work, explain errors, and draft code, configuration files and part of the evaluation question set. All code was run and tested by the group, and every evaluation reference answer was checked against the cited policy page. The updates of 22 December 2026 (sections 5.2 to 5.4, 8 and 9) were drafted with Claude's help from the group's own command outputs; the figures come from the saved CSV, log and screenshot files.
