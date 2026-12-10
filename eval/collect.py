import json, sys, time
import httpx

config, collection, top_k = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = [json.loads(l) for l in open("eval/dataset.jsonl", encoding="utf-8-sig") if l.strip()]
out_path = f"eval/results/{config}.jsonl"
out = open(out_path, "w", encoding="utf-8")

for i, row in enumerate(rows, 1):
    for attempt in range(4):                      # retry on rate-limit 503s
        t = time.perf_counter()
        resp = httpx.post("http://localhost:8080/query", timeout=180,
                          json={"question": row["question"], "top_k": top_k, "collection": collection})
        if resp.status_code == 200:
            break
        print(f"  {row['id']}: HTTP {resp.status_code}, retrying in 30 s")
        time.sleep(30)
    r = resp.json() if resp.status_code == 200 else {"answer": "ERROR", "contexts": [], "abstained": True, "retrieved": []}
    row.update(response=r["answer"], contexts=r["contexts"], abstained=r["abstained"],
               latency_s=round(time.perf_counter() - t, 3), retrieved=r["retrieved"],
               error=resp.status_code != 200)
    out.write(json.dumps(row, ensure_ascii=False) + "\n")
    out.flush()
    print(f"[{i}/{len(rows)}] {row['id']} abstained={row['abstained']} {row['latency_s']}s")
    time.sleep(15)          # stay under Groq's free-tier tokens-per-minute limit
out.close()

rows = [json.loads(l) for l in open(out_path, encoding="utf-8")]
neg = [x for x in rows if not x["answerable"]]
pos = [x for x in rows if x["answerable"]]
print("errors:", sum(x["error"] for x in rows))
print("correct abstention on unanswerable/irrelevant:", sum(x["abstained"] for x in neg), "/", len(neg))
print("wrong abstention on answerable:", sum(x["abstained"] for x in pos), "/", len(pos))