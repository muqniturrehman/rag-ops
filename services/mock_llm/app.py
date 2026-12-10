import asyncio, random, time
from common.service import create_app

app = create_app("mock-llm")

@app.post("/v1/chat/completions")
async def chat(body: dict):
    await asyncio.sleep(random.uniform(0.4, 1.2))
    return {"id": "mock", "object": "chat.completion", "created": int(time.time()), "model": "mock",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": "Mock answer based on [1]."}}],
            "usage": {"prompt_tokens": 800, "completion_tokens": 60, "total_tokens": 860}}