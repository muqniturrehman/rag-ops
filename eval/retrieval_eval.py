import json, os, statistics, sys, time
import httpx
import pandas as pd

config, collection, top_k = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = [json.loads(l) for l in open("eval/dataset.jsonl", encoding="utf-8-sig") if l.strip()]
res = []
for r in rows:
    t = time.perf_counter()
    d = httpx.post("http://localhost:8080/query", timeout=60,
                   json={"question": r["question"], "top_k": top_k, "collection": collection,
                         "retrieve_only": True}).json()
    lat = time.perf_counter() - t
    refs = {(s["file"], s["page"]) for s in r["reference_sources"]}
    ref_files = {s["file"] for s in r["reference_sources"]}
    ranks = [i for i, c in enumerate(d["retrieved"], 1) if (c["file_name"], c["page"]) in refs]
    res.append({"id": r["id"], "answerable": r["answerable"], "page_hit": bool(ranks),
                "file_hit": any(c["file_name"] in ref_files for c in d["retrieved"]),
                "rr": 1 / ranks[0] if ranks else 0.0, "abstained": d["abstained"],
                "top_score": d["top_score"], "latency_ms": lat * 1000})

pos = [x for x in res if x["answerable"]]
neg = [x for x in res if not x["answerable"]]
summary = {
    "config": config, "collection": collection, "top_k": top_k,
    "page_hit_rate": round(sum(x["page_hit"] for x in pos) / len(pos), 3),
    "file_hit_rate": round(sum(x["file_hit"] for x in pos) / len(pos), 3),
    "mrr": round(statistics.mean(x["rr"] for x in pos), 3),
    "correct_abstention": f"{sum(x['abstained'] for x in neg)}/{len(neg)}" if neg else "n/a",
    "wrongly_blocked": f"{sum(x['abstained'] for x in pos)}/{len(pos)}",
    "avg_latency_ms": round(statistics.mean(x["latency_ms"] for x in res), 1),
    "p95_latency_ms": round(pd.Series([x["latency_ms"] for x in res]).quantile(0.95), 1),
}
pd.DataFrame(res).to_csv(f"eval/results/{config}_retrieval.csv", index=False)
out = "eval/results/retrieval_summary.csv"
pd.DataFrame([summary]).to_csv(out, mode="a", header=not os.path.exists(out), index=False)
print(summary)