import time, uuid
from fastapi import FastAPI, Request
from prometheus_fastapi_instrumentator import Instrumentator
from common.logging_setup import get_logger, request_id_var

def create_app(service: str) -> FastAPI:
    app = FastAPI(title=service)
    log = get_logger(service)

    @app.middleware("http")
    async def request_context(request: Request, call_next):
        rid = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        token = request_id_var.set(rid)
        start = time.perf_counter()
        response = await call_next(request)
        if request.url.path not in ("/metrics", "/health"):
            log.info("request done", extra={"path": request.url.path,
                     "status": response.status_code,
                     "duration_ms": round((time.perf_counter() - start) * 1000, 1)})
        response.headers["X-Request-ID"] = rid
        request_id_var.reset(token)
        return response

    @app.get("/health")
    def health():
        return {"status": "ok", "service": service}

    Instrumentator().instrument(app).expose(app, include_in_schema=False)
    return app