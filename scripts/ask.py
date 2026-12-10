import time
import httpx

QUESTIONS = [
    "What risks are covered under the motor insurance policy?",
    "What are the major exclusions under the home insurance policy?",
    "Does international travel insurance cover medical emergencies?",
    "What documents are required to submit a motor insurance claim?",
    "Does motor insurance cover damage caused by flooding?",
    "What is the difference between domestic and international travel insurance coverage?",
    "Under what circumstances can an insurance claim be rejected?",
    "Does home insurance cover theft? What conditions apply?",
    "Does travel insurance cover damage to a spacecraft?",
    "What is the price of Bitcoin today?",
]

for q in QUESTIONS:
    resp = httpx.post("http://localhost:8080/query", json={"question": q}, timeout=120)
    r = resp.json()
    print(f"\nQ: {q}")
    if resp.status_code != 200:
        print(f"  ERROR {resp.status_code}: {r}")
    else:
        top = r["retrieved"][0]["score"] if r["retrieved"] else None
        print(f"  abstained={r['abstained']}  top_score={top}  total_ms={r['latency_ms']['total']}  id={r['request_id']}")
        print("  " + r["answer"][:300].replace("\n", " "))
        print("  citations:", r["citations"])
    time.sleep(8)          # stay under Groq's free-tier tokens-per-minute limit