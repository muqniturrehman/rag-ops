import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = "loadtest/results"
OUT = "docs/graphs"
REPLICAS, USERS = [1, 2], [1, 10, 25, 50, 100]
os.makedirs(OUT, exist_ok=True)

rows = []
for r in REPLICAS:
    for u in USERS:
        f = f"{RES}/r{r}_u{u}_stats.csv"
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f)
        a = d[d["Name"] == "Aggregated"].iloc[0]
        reqs, fails, rps = a["Request Count"], a["Failure Count"], a["Requests/s"]
        rows.append({
            "replicas": r, "users": u,
            "requests": int(reqs), "failures": int(fails),
            "error_pct": round(100 * fails / max(reqs, 1), 2),
            "throughput_rps": round(rps, 2),
            "success_rps": round(rps * (1 - fails / max(reqs, 1)), 2),
            "avg_ms": round(a["Average Response Time"]),
            "p95_ms": a["95%"],
            "max_ms": round(a["Max Response Time"]),
        })

df = pd.DataFrame(rows)
df.to_csv(f"{RES}/summary.csv", index=False)
print(df.to_string(index=False))

LABEL = {1: "1 replica per service", 2: "2 replicas per service (degraded runs)"}
PLOTS = [("success_rps", "Successful requests per second"),
         ("avg_ms", "Average latency (ms)"),
         ("p95_ms", "P95 latency (ms)"),
         ("error_pct", "Error rate (%)")]
for col, label in PLOTS:
    plt.figure(figsize=(7, 4.5))
    for r, g in df.groupby("replicas"):
        plt.plot(g["users"], g[col], marker="o", label=LABEL[r])
    plt.xlabel("Concurrent users")
    plt.ylabel(label)
    plt.title(f"{label} vs concurrent users (mock LLM)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.savefig(f"{OUT}/{col}.png", dpi=150, bbox_inches="tight")
    plt.close()
print("graphs written to", OUT)