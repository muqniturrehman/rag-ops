FROM python:3.11-slim
WORKDIR /app
ENV PIP_DEFAULT_TIMEOUT=60 PIP_RETRIES=20

RUN --mount=type=cache,target=/root/.cache/pip pip install fastapi==0.115.12 "uvicorn[standard]==0.34.2" httpx==0.28.1 tenacity==9.1.2 python-multipart==0.0.20 python-dotenv==1.1.0
RUN --mount=type=cache,target=/root/.cache/pip pip install qdrant-client==1.14.2 redis==5.2.1 openai==1.82.0
RUN --mount=type=cache,target=/root/.cache/pip pip install prometheus-client==0.21.1 prometheus-fastapi-instrumentator==7.1.0 python-json-logger==3.3.0 pymupdf==1.26.0 langchain-text-splitters==0.3.8
RUN --mount=type=cache,target=/root/.cache/pip pip install fastembed==0.6.0

COPY requirements.txt .
RUN pip install -r requirements.txt
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5', cache_dir='/models'); from tokenizers import Tokenizer; Tokenizer.from_pretrained('BAAI/bge-small-en-v1.5').save('/models/tokenizer.json')"
COPY . .
ENV PYTHONUNBUFFERED=1