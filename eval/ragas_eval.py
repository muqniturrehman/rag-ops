import json, os, sys
import pandas as pd
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import evaluate, EvaluationDataset
from ragas.run_config import RunConfig
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import (Faithfulness, ResponseRelevancy, LLMContextPrecisionWithReference,
                           LLMContextRecall, AnswerCorrectness)

config = sys.argv[1]
rows = [json.loads(l) for l in open(f"eval/results/{config}.jsonl", encoding="utf-8")]
pos = [r for r in rows if r["answerable"] and not r.get("error")]
neg = [r for r in rows if not r["answerable"]]

judge = LangchainLLMWrapper(ChatOpenAI(
    model=os.environ.get("JUDGE_MODEL", "openai/gpt-oss-20b"),
    base_url="https://api.groq.com/openai/v1",
    api_key=os.environ["JUDGE_API_KEY"], temperature=0,
    reasoning_effort="low", max_tokens=2048))
emb = LangchainEmbeddingsWrapper(HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2"))

ds = EvaluationDataset.from_list([{
    "user_input": r["question"], "response": r["response"],
    "retrieved_contexts": r["contexts"] or [""], "reference": r["reference_answer"]} for r in pos])

metrics = [Faithfulness(), ResponseRelevancy(strictness=1), LLMContextPrecisionWithReference(),
           LLMContextRecall(), AnswerCorrectness()]
res = evaluate(ds, metrics=metrics, llm=judge, embeddings=emb,
               run_config=RunConfig(max_workers=2, timeout=180, max_retries=8, max_wait=60))
df = res.to_pandas()
df.to_csv(f"eval/results/{config}_ragas.csv", index=False)

summary = {"config": config}
for col in df.select_dtypes("number").columns:
    summary[col] = round(df[col].mean(), 3)
lat = pd.Series([r["latency_s"] for r in rows])
summary["avg_latency_s"] = round(lat.mean(), 3)
summary["p95_latency_s"] = round(lat.quantile(0.95), 3)
summary["correct_abstention"] = f"{sum(r['abstained'] for r in neg)}/{len(neg)}"
summary["wrong_abstention"] = f"{sum(r['abstained'] for r in pos)}/{len(pos)}"
out = "eval/results/summary.csv"
pd.DataFrame([summary]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
print(summary)