# External LLM rate limits (Groq)

Limits for the model used for answer generation, read from the Groq console Limits page on 22 December 2026 (free tier, one account):

| Model | Requests per minute | Requests per day | Tokens per minute | Tokens per day |
|---|---|---|---|---|
| `openai/gpt-oss-20b` | 10 | 100 | 8,000 | 200,000 |

The 8,000 tokens-per-minute figure matches the limit quoted in a Groq 429 error that the generation service logged on 10 December 2026.

## What these limits mean for the system

- **Tokens, not requests, are the binding limit.** One logged request asked for 4,539 tokens (prompt plus response budget), so the 8,000 tokens-per-minute limit allows about one to two real queries per minute. The report estimates about 3,450 tokens per query on average. At 4,539 tokens per query the daily token limit allows roughly 44 queries, and at 3,450 roughly 58, which is fewer than the 100 requests per day.
- **Observed failures.** On 10 December a question returned HTTP 503 because Groq answered 429 (tokens per minute: 4,344 used, 4,539 requested). Generation retried with backoff, then returned a clean "service temporarily unavailable" error instead of crashing. The 16 December `ask.py` run had three further 503 responses; their cause was not identified (they were gateway timeouts, not rate-limit errors).
- **Wrong model name.** With a retired model name in `.env`, Groq returned HTTP 404 `model_not_found`, and generation returned HTTP 503 after about 1.4 s.
- **Load tests use a mock LLM.** The mock replaces Groq so that load tests do not consume the quota, and its results are reported separately from real end-to-end performance. Real-LLM load testing was limited to 1 user (see the report), because 10 or more users would exceed these limits immediately.
- **Evaluation.** Ragas judging uses many LLM calls per question, which is why the evaluation was run on the baseline configuration only and why the parameter experiments compare retrieval metrics instead.

Organization identifiers shown in Groq error messages are not recorded here.