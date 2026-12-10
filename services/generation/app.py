import os, re, time
from fastapi import HTTPException
from openai import OpenAI, APIConnectionError, APITimeoutError, RateLimitError, InternalServerError
from pydantic import BaseModel
from prometheus_client import Counter, Histogram
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential
from common.service import create_app
from common.logging_setup import get_logger

app = create_app("generation")
log = get_logger("generation")
client = OpenAI(base_url=os.environ["LLM_BASE_URL"], api_key=os.environ["GROQ_API_KEY"],
                timeout=30, max_retries=0)
MODEL = os.environ["LLM_MODEL"]
PRICE_IN = float(os.environ["LLM_PRICE_INPUT_PER_M"])
PRICE_OUT = float(os.environ["LLM_PRICE_OUTPUT_PER_M"])
LLM_LAT = Histogram("llm_latency_seconds", "LLM call time",
                    buckets=[0.25, 0.5, 1, 1.5, 2, 3, 5, 8, 13, 20, 30])
TOKENS = Counter("llm_tokens_total", "Tokens used", ["type"])
COST = Counter("llm_cost_usd_total", "Estimated LLM cost in USD")
LLM_ERRORS = Counter("llm_errors_total", "Failed LLM calls after retries", ["error"])

SYSTEM = ("You answer questions about UBL Insurers policy documents using ONLY the numbered context passages.\n"
          "- If any passage contains information relevant to the question, answer with what the passages say, "
          "even if it is only part of the answer, and say briefly what the passages do not cover.\n"
          "- Cite every fact with its passage number in square brackets, like [1] or [2]. "
          "Every answer must contain at least one citation.\n"
          "- Only if NONE of the passages is relevant, reply exactly: "
          "\"I don't have enough information in the policy documents to answer that.\"\n"
          "- Never use outside knowledge. Answer in at most 5 sentences.")

class GenerateRequest(BaseModel):
    query: str
    chunks: list[dict]

@retry(retry=retry_if_exception_type((APIConnectionError, APITimeoutError, RateLimitError, InternalServerError)),
       stop=stop_after_attempt(5), wait=wait_exponential(min=2, max=30), reraise=True)
def call_llm(messages):
    return client.chat.completions.create(model=MODEL, messages=messages,
                                          temperature=0.1, max_tokens=2048,
                                          reasoning_effort="low")

@app.post("/generate")
def generate(req: GenerateRequest):
    context = "\n\n".join(
        f"[{i}] ({c['file_name']}, page {c['page']}, section: {c['section']})\n{c['text']}"
        for i, c in enumerate(req.chunks, start=1))
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {req.query}"}]
    start = time.perf_counter()
    try:
        resp = call_llm(messages)
    except Exception as e:
        LLM_ERRORS.labels(type(e).__name__).inc()
        log.error("llm call failed", extra={"error": type(e).__name__, "detail": str(e)[:400]})
        raise HTTPException(503, "The answer service is temporarily unavailable. Please try again.")
    LLM_LAT.observe(time.perf_counter() - start)
    answer = resp.choices[0].message.content or ""
    t_in, t_out = resp.usage.prompt_tokens, resp.usage.completion_tokens
    TOKENS.labels("input").inc(t_in)
    TOKENS.labels("output").inc(t_out)
    cost = t_in * PRICE_IN / 1e6 + t_out * PRICE_OUT / 1e6
    COST.inc(cost)
    cited = sorted({int(n) for n in re.findall(r"[\[【](\d+)[\]】]", answer) if 0 < int(n) <= len(req.chunks)})
    citations = [{"ref": n, "file_name": req.chunks[n - 1]["file_name"],
                  "page": req.chunks[n - 1]["page"], "section": req.chunks[n - 1]["section"]} for n in cited]
    return {"answer": answer, "citations": citations, "tokens_in": t_in,
            "tokens_out": t_out, "cost_usd": round(cost, 6)}