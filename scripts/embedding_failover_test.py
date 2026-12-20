import sys
import time
import httpx

N = int(sys.argv[1]) if len(sys.argv) > 1 else 120
ok = fail = 0
worst = 0.0
for i in range(1, N + 1):
    t = time.time()
    try:
        r = httpx.post("http://retrieval:8000/retrieve",
                       json={"query": "Does motor insurance cover flooding?"}, timeout=60)
        good = r.status_code == 200 and len(r.json().get("chunks", [])) > 0
        status = r.status_code
    except Exception as e:
        good, status = False, type(e).__name__
    dt = time.time() - t
    worst = max(worst, dt)
    ok += good
    fail += (not good)
    print(f"{time.strftime('%H:%M:%S')} #{i:03d} status={status} {dt:5.2f}s {'ok' if good else 'FAIL'}", flush=True)
    time.sleep(1)
print(f"done: ok={ok} fail={fail} worst={worst:.2f}s")